// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Unit and fault-injection tests for the double-buffered WAL flush pipeline.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use arrow_array::{Int32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use lance_core::Error;
use rstest::rstest;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::pipeline::{WalFlushLoop, WalPipelineConfig, WalPipelineMemoryBudget};
use super::{
    TriggerWalFlush, WalAppender, WalFlushSource, WalFlusher, WalOnlyState, WalRetryConfig,
    WalTailer, WriterCursors, estimate_ipc_bytes, serialize_appender_batches,
    serialize_pipelined_appender_batches,
};
use crate::dataset::mem_wal::DEFAULT_BLOB_UPLOAD_DEADLINE;
use crate::dataset::mem_wal::manifest::ShardManifestStore;
use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
use crate::dataset::mem_wal::test_util::failing_memory_store;
use crate::dataset::mem_wal::util::{WatchableOnceCell, shard_wal_path, wal_entry_filename};
use crate::dataset::mem_wal::write::stats::new_shared_stats;
use crate::dataset::mem_wal::write::{ShardWriter, ShardWriterConfig};

fn test_schema() -> Arc<Schema> {
    let mut id_field = Field::new("id", DataType::Int32, false);
    id_field.set_metadata(
        [(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        )]
        .into_iter()
        .collect(),
    );
    Arc::new(Schema::new(vec![
        id_field,
        Field::new("payload", DataType::Utf8, false),
    ]))
}

fn make_batch(
    schema: &Arc<Schema>,
    start_id: i32,
    count: usize,
    payload_len: usize,
) -> RecordBatch {
    let ids: Vec<i32> = (start_id..start_id + count as i32).collect();
    let val = "x".repeat(payload_len);
    let payloads: Vec<&str> = (0..count).map(|_| val.as_str()).collect();
    RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringArray::from(payloads)),
        ],
    )
    .unwrap()
}

#[tokio::test]
async fn test_double_buffer_overlaps_encode_with_held_put() {
    let (store, base, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_overlap";
    let manifest_store = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        dir_id,
        shard_id,
        2,
    ));
    let (epoch, _) = manifest_store.claim_epoch(1).await.unwrap();
    let appender = Arc::new(WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        dir_id,
        shard_id,
        Arc::clone(&manifest_store),
        epoch,
        1,
        WalRetryConfig::default(),
    ));
    let cursors = Arc::new(WriterCursors::new(true));
    let flusher = Arc::new(WalFlusher::with_cursors(appender, cursors));
    let wal_only = Arc::new(WalOnlyState::default());

    let schema = test_schema();
    // Each batch is ~128 KiB (> BLOCKING_ENCODE_THRESHOLD_BYTES and > max_wal_buffer_size).
    let b1 = make_batch(&schema, 0, 128, 1024);
    let b2 = make_batch(&schema, 128, 128, 1024);
    let batch_bytes = b1.get_array_memory_size();

    let wal_entry_1 = shard_wal_path(&base, dir_id, &shard_id).join(wal_entry_filename(1));
    let (entered_put1, release_put1) = controls.hold_next_put(wal_entry_1);

    let (tx, rx) = mpsc::unbounded_channel();
    let budget = WalPipelineMemoryBudget::with_custom_limits(4 * 1024 * 1024, 16 * 1024 * 1024);
    let overlap_counter = Arc::new(AtomicUsize::new(0));
    let wal_loop = WalFlushLoop::new(
        Arc::clone(&flusher),
        None,
        Some(Arc::clone(&wal_only)),
        WalPipelineConfig {
            flush_interval: None,
            max_wal_buffer_size: batch_bytes,
            max_in_flight_puts: 1,
            blob_upload_deadline: DEFAULT_BLOB_UPLOAD_DEADLINE,
            fence_position: None,
            initial_next_wal_position: 1,
            memory_budget: budget.clone(),
        },
        new_shared_stats(),
        None,
        rx,
    )
    .with_overlap_counter(Arc::clone(&overlap_counter));

    let cancel = CancellationToken::new();
    let handle = tokio::spawn(wal_loop.run(cancel.clone()));

    // Push batch #1 and start PUT #1 (held inside the object store).
    wal_only.push(vec![b1]);
    tx.send(TriggerWalFlush {
        source: WalFlushSource::WalOnly {
            state: Arc::clone(&wal_only),
        },
        end_batch_position: 1,
        done: None,
    })
    .unwrap();

    // Wait until PUT #1 is actively blocked inside the object store.
    tokio::time::timeout(Duration::from_secs(5), entered_put1)
        .await
        .expect("PUT #1 should start")
        .unwrap();

    // Now push batch #2 with a completion barrier while PUT #1 is still held.
    wal_only.push(vec![b2]);
    let done = WatchableOnceCell::new();
    let mut done_reader = done.reader();
    tx.send(TriggerWalFlush {
        source: WalFlushSource::WalOnly {
            state: Arc::clone(&wal_only),
        },
        end_batch_position: 2,
        done: Some(done),
    })
    .unwrap();

    // While PUT #1 is still held, Stage 1 must finish encoding slice #2 into
    // `ready_encoded` (`overlapped_encodes >= 1`).
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while overlap_counter.load(Ordering::Relaxed) == 0 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "Stage 1 failed to overlap encode of slice #2 while PUT #1 was held"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        budget.shard_in_flight_bytes() > 0,
        "in-flight + encoded reservations should be accounted while PUT #1 is held"
    );

    // Release PUT #1; slice #2 should immediately promote and complete.
    release_put1.send(()).unwrap();
    let res = tokio::time::timeout(Duration::from_secs(5), done_reader.await_value())
        .await
        .expect("both slices should finish after releasing PUT #1")
        .unwrap()
        .unwrap();
    assert_eq!(res.entry.unwrap().position, 2);
    assert_eq!(flusher.durable(), 2);
    assert_eq!(wal_only.batch_count(), 0);
    assert_eq!(
        budget.shard_in_flight_bytes(),
        0,
        "all transient buffer reservations must release after PUT completion"
    );

    // Verify both WAL entries replay in exact order with all 256 rows.
    let tailer = WalTailer::new(store, base, dir_id, shard_id);
    let mut total_ids: Vec<i32> = Vec::new();
    let mut pos = 1u64;
    while let Some(entry) = tailer.read_entry(pos).await.unwrap() {
        for batch in entry.batches {
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            total_ids.extend(ids.values());
        }
        pos += 1;
    }
    assert_eq!(total_ids, (0..256).collect::<Vec<i32>>());

    cancel.cancel();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_write_group_atomicity_never_splits_multi_batch_put() {
    let schema = test_schema();
    // 3 batches in one atomic write group; total exceeds max_wal_buffer_size.
    let group = vec![
        make_batch(&schema, 0, 10, 64),
        make_batch(&schema, 10, 10, 64),
        make_batch(&schema, 20, 10, 64),
    ];
    let single_batch_bytes = group[0].get_array_memory_size();

    // Verify BatchStore records write-group boundaries privately without
    // changing StoredBatch's public fields.
    let batch_store = BatchStore::with_capacity(16);
    batch_store.append_batches(group.clone()).unwrap();
    assert!(!batch_store.is_end_of_write(0));
    assert!(!batch_store.is_end_of_write(1));
    assert!(batch_store.is_end_of_write(2));

    // Verify WalOnlyState::snapshot_from returns the complete 3-batch write
    // group even when `max_bytes` is smaller than 1 batch.
    let wal_only = WalOnlyState::default();
    wal_only.push(group);
    wal_only.push(vec![make_batch(&schema, 30, 10, 64)]);

    let slice1 = wal_only
        .snapshot_from(0, 4, single_batch_bytes / 2)
        .expect("should yield full write group");
    assert_eq!(slice1.batches.len(), 3);
    assert_eq!(slice1.global_end, 3);

    // Even before `commit_flushed(3)` runs (simulating slice1 still in-flight),
    // `snapshot_from(3, 4, ...)` must index by `from_global - head_batch_position`
    // and return the second write group cleanly.
    let slice2 = wal_only
        .snapshot_from(3, 4, single_batch_bytes / 2)
        .expect("should yield second write group while first is still in flight");
    assert_eq!(slice2.batches.len(), 1);
    assert_eq!(slice2.global_end, 4);
}

#[tokio::test]
async fn test_memory_budget_clamp_ordering_and_primary_forward_progress() {
    // Tiny `max_unflushed_memtable_bytes` must NOT panic inside `.clamp(...)`.
    let tiny = WalPipelineMemoryBudget::for_double_buffer(1024, 1024);
    assert_eq!(tiny.shard_in_flight_bytes(), 0);

    // Zero global speculative pool blocks speculative overlap, but a shard's
    // primary slot (`in_flight == 0`) still makes forward progress.
    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_zero_pool";
    let manifest_store = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        dir_id,
        shard_id,
        2,
    ));
    let (epoch, _) = manifest_store.claim_epoch(1).await.unwrap();
    let appender = Arc::new(WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        dir_id,
        shard_id,
        manifest_store,
        epoch,
        1,
        WalRetryConfig::default(),
    ));
    let flusher = Arc::new(WalFlusher::with_cursors(
        appender,
        Arc::new(WriterCursors::new(true)),
    ));
    let wal_only = Arc::new(WalOnlyState::default());

    let schema = test_schema();
    let b1 = make_batch(&schema, 0, 32, 512);
    let b2 = make_batch(&schema, 32, 32, 512);
    let b_size = b1.get_array_memory_size();

    let (tx, rx) = mpsc::unbounded_channel();
    let overlap_counter = Arc::new(AtomicUsize::new(0));
    let wal_loop = WalFlushLoop::new(
        Arc::clone(&flusher),
        None,
        Some(Arc::clone(&wal_only)),
        WalPipelineConfig {
            flush_interval: None,
            max_wal_buffer_size: b_size,
            max_in_flight_puts: 1,
            blob_upload_deadline: DEFAULT_BLOB_UPLOAD_DEADLINE,
            fence_position: None,
            initial_next_wal_position: 1,
            // 0-byte per-shard and 0-byte global pool: speculative encode must
            // be rejected, yet primary slots must still complete both slices.
            memory_budget: WalPipelineMemoryBudget::with_custom_limits(0, 0),
        },
        new_shared_stats(),
        None,
        rx,
    )
    .with_overlap_counter(Arc::clone(&overlap_counter));

    let cancel = CancellationToken::new();
    let handle = tokio::spawn(wal_loop.run(cancel.clone()));

    wal_only.push(vec![b1]);
    wal_only.push(vec![b2]);
    let done = WatchableOnceCell::new();
    let mut reader = done.reader();
    tx.send(TriggerWalFlush {
        source: WalFlushSource::WalOnly {
            state: Arc::clone(&wal_only),
        },
        end_batch_position: 2,
        done: Some(done),
    })
    .unwrap();

    tokio::time::timeout(Duration::from_secs(5), reader.await_value())
        .await
        .expect("primary forward-progress floor must drain even with 0 speculative budget")
        .unwrap()
        .unwrap();
    assert_eq!(flusher.durable(), 2);
    assert_eq!(
        overlap_counter.load(Ordering::Relaxed),
        0,
        "0-byte speculative pool must suppress speculative overlap"
    );

    cancel.cancel();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_next_pending_advances_active_trigger_while_frozen_flushing() {
    let (store, base, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let schema = test_schema();
    let sample_batch = make_batch(&schema, 0, 16, 256);
    let batch_bytes = sample_batch.get_array_memory_size();

    let config = ShardWriterConfig {
        shard_id,
        dir_id: "dir_active_trigger".to_string(),
        durable_write: false,
        // Use the maximum allowed interval (60s) so the ticker never fires
        // during the test and flushing is driven purely by `NextPending`.
        max_wal_flush_interval: Some(Duration::from_secs(60)),
        max_wal_buffer_size: batch_bytes,
        // Keep memtable large enough to hold several batches before freezing.
        max_memtable_size: batch_bytes * 100,
        max_memtable_rows: 10_000,
        max_memtable_batches: 100,
        max_unflushed_memtable_bytes: 64 * 1024 * 1024,
        ..Default::default()
    };

    let writer = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        config,
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();

    // Hold WAL entry #1 so the frozen memtable's flush stays in-flight.
    let wal_entry_1 =
        shard_wal_path(&base, "dir_active_trigger", &shard_id).join(wal_entry_filename(1));
    let (entered_put1, release_put1) = controls.hold_next_put(wal_entry_1);

    // Write into G1 and freeze it (triggers WAL entry #1).
    writer
        .put(vec![make_batch(&schema, 0, 16, 256)])
        .await
        .unwrap();
    writer.force_freeze_active().await.unwrap();

    tokio::time::timeout(Duration::from_secs(5), entered_put1)
        .await
        .expect("G1 WAL flush should start")
        .unwrap();

    // While G1 is still flushing (`G1` is the oldest pending store), write into
    // active G2 crossing `max_wal_buffer_size` (sending `NextPending`).
    writer
        .put(vec![make_batch(&schema, 100, 32, 256)])
        .await
        .unwrap();

    // Release G1's WAL PUT. Because `NextPending` advanced
    // `triggered_target_global_end` to active G2's `global_end`, G2's batches
    // must flush automatically WITHOUT any ticker or `close()`.
    release_put1.send(()).unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while writer.stats().wal_flush_count < 2 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "active memtable size trigger was dropped while frozen memtable was flushing (wal_flush_count={})",
            writer.stats().wal_flush_count
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    writer.close().await.unwrap();
}

#[tokio::test]
async fn test_tickerless_multi_slice_close_drain() {
    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let schema = test_schema();
    let sample_batch = make_batch(&schema, 0, 16, 512);
    let batch_bytes = sample_batch.get_array_memory_size();

    let config = ShardWriterConfig {
        shard_id,
        dir_id: "dir_tickerless".to_string(),
        durable_write: false,
        // Use the maximum allowed interval (60s) so the ticker never fires
        // during the test and flushing is driven purely by `NextPending`.
        max_wal_flush_interval: Some(Duration::from_secs(60)),
        max_wal_buffer_size: batch_bytes,
        max_memtable_size: batch_bytes * 100,
        max_memtable_rows: 10_000,
        max_memtable_batches: 100,
        max_unflushed_memtable_bytes: 64 * 1024 * 1024,
        ..Default::default()
    };

    let writer = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        config,
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();

    for i in 0..4 {
        writer
            .put(vec![make_batch(&schema, i * 16, 16, 512)])
            .await
            .unwrap();
    }
    writer.close().await.unwrap();

    let tailer = WalTailer::new(store, base, "dir_tickerless", shard_id);
    let mut rows = 0usize;
    let mut entries = 0usize;
    let mut pos = 1u64;
    while let Some(entry) = tailer.read_entry(pos).await.unwrap() {
        entries += 1;
        rows += entry
            .batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>();
        pos += 1;
    }
    assert_eq!(rows, 64);
    assert!(entries >= 1);
}

#[tokio::test]
async fn test_pipeline_flush_updates_wal_entry_position_before_durable() {
    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_pipeline_pos";
    let manifest_store = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        dir_id,
        shard_id,
        2,
    ));
    let (epoch, _) = manifest_store.claim_epoch(1).await.unwrap();
    let appender = Arc::new(WalAppender::with_claimed_epoch(
        store,
        base,
        dir_id,
        shard_id,
        manifest_store,
        epoch,
        1,
        WalRetryConfig::default(),
    ));
    let flusher = Arc::new(WalFlusher::with_cursors(
        appender,
        Arc::new(WriterCursors::new(true)),
    ));
    let wal_only = Arc::new(WalOnlyState::default());

    let schema = test_schema();
    wal_only.push(vec![make_batch(&schema, 0, 8, 32)]);

    let (tx, rx) = mpsc::unbounded_channel();
    let wal_loop = WalFlushLoop::new(
        Arc::clone(&flusher),
        None,
        Some(Arc::clone(&wal_only)),
        WalPipelineConfig {
            flush_interval: None,
            max_wal_buffer_size: 1024,
            max_in_flight_puts: 1,
            blob_upload_deadline: DEFAULT_BLOB_UPLOAD_DEADLINE,
            fence_position: None,
            initial_next_wal_position: 1,
            memory_budget: WalPipelineMemoryBudget::for_double_buffer(1024, 64 * 1024),
        },
        new_shared_stats(),
        None,
        rx,
    );
    let cancel = CancellationToken::new();
    let handle = tokio::spawn(wal_loop.run(cancel.clone()));

    let done = WatchableOnceCell::new();
    let mut reader = done.reader();
    tx.send(TriggerWalFlush {
        source: WalFlushSource::WalOnly {
            state: Arc::clone(&wal_only),
        },
        end_batch_position: 1,
        done: Some(done),
    })
    .unwrap();

    let res = tokio::time::timeout(Duration::from_secs(5), reader.await_value())
        .await
        .expect("pipeline flush should finish")
        .unwrap()
        .unwrap();
    assert_eq!(res.entry.unwrap().position, 1);
    assert_eq!(flusher.last_flushed_wal_entry_position(), 1);
    assert_eq!(flusher.durable(), 1);

    cancel.cancel();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_channel_closed_exits_cleanly() {
    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_closed_rx";
    let manifest_store = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        dir_id,
        shard_id,
        2,
    ));
    let (epoch, _) = manifest_store.claim_epoch(1).await.unwrap();
    let appender = Arc::new(WalAppender::with_claimed_epoch(
        store,
        base,
        dir_id,
        shard_id,
        manifest_store,
        epoch,
        1,
        WalRetryConfig::default(),
    ));
    let flusher = Arc::new(WalFlusher::with_cursors(
        appender,
        Arc::new(WriterCursors::new(true)),
    ));

    let (tx, rx) = mpsc::unbounded_channel();
    let wal_loop = WalFlushLoop::new(
        flusher,
        None,
        Some(Arc::new(WalOnlyState::default())),
        WalPipelineConfig {
            flush_interval: Some(Duration::from_millis(20)),
            max_wal_buffer_size: 1024,
            max_in_flight_puts: 1,
            blob_upload_deadline: DEFAULT_BLOB_UPLOAD_DEADLINE,
            fence_position: None,
            initial_next_wal_position: 1,
            memory_budget: WalPipelineMemoryBudget::for_double_buffer(1024, 64 * 1024),
        },
        new_shared_stats(),
        None,
        rx,
    );

    let cancel = CancellationToken::new();
    let handle = tokio::spawn(wal_loop.run(cancel));
    drop(tx);

    tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("WalFlushLoop must exit promptly when flush_rx closes")
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn test_external_poison_drains_queued_done_waiters() {
    let (store, base, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_ext_poison";
    let manifest_store = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        dir_id,
        shard_id,
        2,
    ));
    let (epoch, _) = manifest_store.claim_epoch(1).await.unwrap();
    let appender = Arc::new(WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        dir_id,
        shard_id,
        manifest_store,
        epoch,
        1,
        WalRetryConfig::default(),
    ));
    let flusher = Arc::new(WalFlusher::with_cursors(
        appender,
        Arc::new(WriterCursors::new(true)),
    ));
    let wal_only = Arc::new(WalOnlyState::default());

    let schema = test_schema();
    wal_only.push(vec![make_batch(&schema, 0, 8, 64)]);

    let wal_entry_1 = shard_wal_path(&base, dir_id, &shard_id).join(wal_entry_filename(1));
    let (entered_put1, _release_put1) = controls.hold_next_put(wal_entry_1);

    let (tx, rx) = mpsc::unbounded_channel();
    let wal_loop = WalFlushLoop::new(
        Arc::clone(&flusher),
        None,
        Some(Arc::clone(&wal_only)),
        WalPipelineConfig {
            flush_interval: None,
            max_wal_buffer_size: 1024,
            max_in_flight_puts: 1,
            blob_upload_deadline: DEFAULT_BLOB_UPLOAD_DEADLINE,
            fence_position: None,
            initial_next_wal_position: 1,
            memory_budget: WalPipelineMemoryBudget::for_double_buffer(1024, 64 * 1024),
        },
        new_shared_stats(),
        None,
        rx,
    );
    let cancel = CancellationToken::new();
    let handle = tokio::spawn(wal_loop.run(cancel.clone()));

    let done = WatchableOnceCell::new();
    let mut reader = done.reader();
    tx.send(TriggerWalFlush {
        source: WalFlushSource::WalOnly {
            state: Arc::clone(&wal_only),
        },
        end_batch_position: 1,
        done: Some(done),
    })
    .unwrap();

    tokio::time::timeout(Duration::from_secs(5), entered_put1)
        .await
        .expect("PUT #1 should start")
        .unwrap();

    // Poison externally (e.g., IndexApplyHandler or MemTableFlushHandler)
    // WITHOUT sending any subsequent WAL trigger.
    flusher.poison(&lance_core::Error::writer_poisoned(
        "external index failure",
    ));

    let res = tokio::time::timeout(Duration::from_secs(5), reader.await_value())
        .await
        .expect("external poison must immediately wake queued done waiters")
        .unwrap();
    assert!(
        res.is_err(),
        "queued done waiter must observe terminal poison error"
    );

    cancel.cancel();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_wal_only_preserves_caller_metadata_across_puts_and_rejects_mixed_single_put() {
    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let base_schema = test_schema();

    let config = ShardWriterConfig {
        shard_id,
        dir_id: "dir_meta_preserve".to_string(),
        enable_memtable: false,
        durable_write: false,
        max_wal_flush_interval: Some(Duration::from_secs(60)),
        max_wal_buffer_size: 64 * 1024,
        ..Default::default()
    };

    let writer = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        config,
        Arc::clone(&base_schema),
        vec![],
    )
    .await
    .unwrap();

    // Two distinct caller schemas carrying custom non-reserved schema and field
    // metadata while matching the shard's logical columns/types.
    let mut payload_v1 = Field::new("payload", DataType::Utf8, false);
    payload_v1.set_metadata(
        [("custom_meta".to_string(), "v1".to_string())]
            .into_iter()
            .collect(),
    );
    let schema_v1 = Arc::new(Schema::new_with_metadata(
        vec![base_schema.field(0).clone(), payload_v1],
        [("caller_schema_k".to_string(), "s1".to_string())]
            .into_iter()
            .collect(),
    ));

    let mut payload_v2 = Field::new("payload", DataType::Utf8, false);
    payload_v2.set_metadata(
        [("custom_meta".to_string(), "v2".to_string())]
            .into_iter()
            .collect(),
    );
    let schema_v2 = Arc::new(Schema::new_with_metadata(
        vec![base_schema.field(0).clone(), payload_v2],
        [("caller_schema_k".to_string(), "s2".to_string())]
            .into_iter()
            .collect(),
    ));

    let b1 = make_batch(&schema_v1, 0, 4, 32);
    let b2 = make_batch(&schema_v2, 4, 4, 32);

    // Mixing differing Arrow schemas/metadata inside ONE atomic put() is
    // rejected upfront instead of spinning in Stage 1 or dropping metadata.
    let err = writer
        .put(vec![b1.clone(), b2.clone()])
        .await
        .expect_err("single put() mixing differing metadata must fail upfront");
    assert!(
        matches!(err, lance_core::Error::InvalidInput { .. }),
        "expected InvalidInput, got: {err}"
    );

    // Separate puts carrying distinct custom metadata are both queued, split at
    // the schema boundary by `WalOnlyState::snapshot_from`, and preserve every
    // custom schema/field metadata key verbatim for `WalTailer::read_entry`.
    tokio::time::timeout(Duration::from_secs(5), async {
        writer.put(vec![b1]).await.unwrap();
        writer.put(vec![b2]).await.unwrap();
    })
    .await
    .expect("WAL-only puts with distinct custom metadata must not spin");
    writer.close().await.unwrap();

    let tailer = WalTailer::new(store, base, "dir_meta_preserve", shard_id);
    let e1 = tailer.read_entry(1).await.unwrap().unwrap();
    let e2 = tailer.read_entry(2).await.unwrap().unwrap();
    assert!(tailer.read_entry(3).await.unwrap().is_none());

    assert_eq!(
        e1.batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        4
    );
    assert_eq!(
        e2.batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        4
    );
    assert_eq!(
        e1.batches[0].schema_ref().metadata().get("caller_schema_k"),
        Some(&"s1".to_string())
    );
    assert_eq!(
        e1.batches[0]
            .schema_ref()
            .field(1)
            .metadata()
            .get("custom_meta"),
        Some(&"v1".to_string())
    );
    assert_eq!(
        e2.batches[0].schema_ref().metadata().get("caller_schema_k"),
        Some(&"s2".to_string())
    );
    assert_eq!(
        e2.batches[0]
            .schema_ref()
            .field(1)
            .metadata()
            .get("custom_meta"),
        Some(&"v2".to_string())
    );
}

#[tokio::test]
async fn test_memtable_put_accepts_mixed_custom_metadata_in_single_write() {
    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let base_schema = test_schema();

    let config = ShardWriterConfig {
        shard_id,
        dir_id: "dir_mt_mixed_meta".to_string(),
        enable_memtable: true,
        durable_write: true,
        max_wal_flush_interval: Some(Duration::from_millis(20)),
        max_wal_buffer_size: 64 * 1024,
        ..Default::default()
    };

    let writer = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        config,
        Arc::clone(&base_schema),
        vec![],
    )
    .await
    .unwrap();

    let schema_a = Arc::new(Schema::new_with_metadata(
        base_schema.fields().iter().cloned().collect::<Vec<_>>(),
        [("source".to_string(), "A".to_string())]
            .into_iter()
            .collect(),
    ));
    let schema_b = Arc::new(Schema::new_with_metadata(
        base_schema.fields().iter().cloned().collect::<Vec<_>>(),
        [("source".to_string(), "B".to_string())]
            .into_iter()
            .collect(),
    ));

    let b1 = make_batch(&schema_a, 0, 4, 32);
    let b2 = make_batch(&schema_b, 4, 4, 32);

    // MemTable mode conforms every batch to the storage schema in
    // `Incoming::shape`, so mixed custom metadata inside one atomic `put()`
    // must continue to succeed.
    writer.put(vec![b1, b2]).await.unwrap();
    assert_eq!(writer.memtable_stats().await.unwrap().row_count, 8);
    writer.close().await.unwrap();
}

#[test]
fn test_zero_copy_slice_ipc_estimate_does_not_inflate_shared_parent_buffer() {
    let schema = test_schema();
    // 10,000 rows × 1 KiB payload ≈ 10 MiB parent buffer.
    let parent = make_batch(&schema, 0, 10_000, 1024);
    let slices: Vec<RecordBatch> = (0..100).map(|i| parent.slice(i, 1)).collect();
    let est = estimate_ipc_bytes(&slices);
    // 100 slices × ~1 KiB + per-batch overhead (~4 KiB) ≈ 500 KiB — MUST be
    // orders of magnitude smaller than 100 × 10 MiB (1 GiB).
    assert!(
        est < 2 * 1024 * 1024,
        "slice-aware IPC estimate should not double-count shared parent buffers (got {est} bytes)"
    );
}

#[test]
fn test_wide_schema_many_tiny_batches_ipc_estimate_covers_actual_wire_size() {
    // 1,024 one-row batches with 256 Int32 columns: 64-byte Arrow IPC buffer
    // alignment (16 MiB) + FlatBuffers FieldNode/Buffer metadata (~12+ MiB)
    // produces ~28+ MiB on the wire even though raw row data is only 1 MiB.
    let fields: Vec<Field> = (0..256)
        .map(|i| Field::new(format!("c{i}"), DataType::Int32, false))
        .collect();
    let schema = Arc::new(Schema::new(fields));
    let cols: Vec<Arc<dyn arrow_array::Array>> = (0..256)
        .map(|i| Arc::new(Int32Array::from(vec![i])) as Arc<dyn arrow_array::Array>)
        .collect();
    let one_row = RecordBatch::try_new(schema, cols).unwrap();
    let batches: Vec<RecordBatch> = (0..1024).map(|_| one_row.clone()).collect();

    let actual_bytes = serialize_appender_batches(&batches, 1, None, None)
        .unwrap()
        .len();
    let estimated_bytes = estimate_ipc_bytes(&batches);
    assert!(
        estimated_bytes >= actual_bytes,
        "IPC wire estimate ({estimated_bytes} B) must cover actual wide-schema aligned wire size ({actual_bytes} B)"
    );

    // Must be rejected as a speculative overlap slice under a 20 MiB
    // per-shard speculative budget.
    let budget = WalPipelineMemoryBudget::with_custom_limits(20 * 1024 * 1024, 256 * 1024 * 1024);
    assert!(
        !budget.try_reserve_speculative_for_test(estimated_bytes),
        "wide-schema slice ({estimated_bytes} B) must not bypass the 20 MiB per-shard speculative cap"
    );
}

#[test]
fn test_dictionary_replacement_ipc_estimate_covers_actual_wire_size() {
    use arrow_array::{DictionaryArray, types::Int32Type};

    let dict_field = Field::new(
        "d",
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        false,
    );
    let schema = Arc::new(Schema::new(vec![dict_field]));

    // 64 batches where every batch introduces a distinct dictionary so
    // `arrow_ipc` emits a replacement `DictionaryBatch` message per batch.
    let batches: Vec<RecordBatch> = (0..64)
        .map(|i| {
            let values: Vec<String> = (0..32).map(|j| format!("dict_{i}_val_{j:04}")).collect();
            let refs: Vec<&str> = values.iter().map(String::as_str).collect();
            let dict: DictionaryArray<Int32Type> = refs.into_iter().collect();
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(dict)]).unwrap()
        })
        .collect();

    let actual_bytes = serialize_appender_batches(&batches, 1, None, None)
        .unwrap()
        .len();
    let estimated_bytes = estimate_ipc_bytes(&batches);
    assert!(
        estimated_bytes >= actual_bytes,
        "IPC estimate ({estimated_bytes} B) must cover dictionary-replacement wire size ({actual_bytes} B)"
    );
}

#[rstest]
#[case::abort(false)]
#[case::drop(true)]
#[tokio::test]
async fn test_writer_teardown_cancels_blob_pack(#[case] drop_writer: bool) {
    use crate::blob::{BlobArrayBuilder, BlobFieldOptions, blob_field_with_options};
    use std::num::NonZeroUsize;

    let (store, base, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_blob_abort";

    let mut id_field = Field::new("id", DataType::Int32, false);
    id_field.set_metadata(
        [(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        )]
        .into_iter()
        .collect(),
    );
    let blob_field = blob_field_with_options(
        "blob",
        true,
        BlobFieldOptions {
            inline_size_threshold: Some(4),
            dedicated_size_threshold: NonZeroUsize::new(8),
        },
    );
    let schema = Arc::new(Schema::new(vec![id_field, blob_field]));

    let config = ShardWriterConfig {
        shard_id,
        dir_id: dir_id.to_string(),
        durable_write: true,
        max_wal_flush_interval: Some(Duration::from_millis(20)),
        max_wal_buffer_size: 1,
        ..Default::default()
    };

    let writer = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        config,
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();

    // Hold the `.blob` sidecar PUT that Stage 1 triggers inside `finish_blob_pack()`.
    let (entered_blob_put, mut release_blob_put) = controls.hold_next_blob_put();

    // 6-byte blob sits between inline (4) and dedicated (8), so `put_no_wait`
    // buffers it into the shared Blob v2 pack and Stage 1 finalizes the `.blob`
    // sidecar asynchronously.
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_bytes(b"packed").unwrap();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(blobs.finish().unwrap()),
        ],
    )
    .unwrap();
    let (_, watcher) = writer.put_no_wait(vec![batch]).await.unwrap();

    // Wait until Stage 1 is actively suspended inside the `.blob` sidecar PUT.
    tokio::time::timeout(Duration::from_secs(5), entered_blob_put)
        .await
        .expect("Stage 1 must start finish_blob_pack() .blob PUT")
        .unwrap();

    if drop_writer {
        let mut watcher = watcher.unwrap();
        let mut wait = std::pin::pin!(watcher.wait());
        assert!(futures::poll!(&mut wait).is_pending());
        drop(writer);
        tokio::time::timeout(Duration::from_secs(5), release_blob_put.closed())
            .await
            .expect("dropping the writer must cancel a blocked Blob v2 upload");
        let error = tokio::time::timeout(Duration::from_secs(1), wait)
            .await
            .expect("dropping the writer must wake the durability watcher")
            .expect_err("the blocked write never became durable");
        assert!(matches!(error, Error::IO { .. }));
        assert!(error.to_string().contains("ShardWriter stopped"), "{error}");
    } else {
        tokio::time::timeout(Duration::from_secs(5), writer.abort())
            .await
            .expect("abort() must not hang on a blocked Blob v2 upload")
            .unwrap();
    }

    assert!(
        release_blob_put.is_closed(),
        "writer teardown must stop the blocked Blob v2 upload"
    );
}

#[test]
fn test_wal_encode_buffer_pool_reuses_bounds_and_clears() {
    use super::pipeline::{PooledWalBytes, SpeculativePool, WalEncodeBufferPool};
    use tokio::sync::Semaphore;

    // 1 MiB custom semaphore (16 permits of 64 KiB each).
    let sem = Arc::new(Semaphore::new(16));
    let pool = WalEncodeBufferPool::new(
        SpeculativePool::Custom(Arc::clone(&sem)),
        2,
        256 * 1024,
        512 * 1024,
    );
    assert_eq!(pool.pooled_len(), 0);
    assert_eq!(sem.available_permits(), 16);

    // First buffer returns to the pool when its `Bytes` owner drops, charges
    // exact semaphore permits for its capacity, and is reused for a matching
    // estimated size without reallocating.
    let mut buf1 = Vec::with_capacity(128 * 1024);
    buf1.extend_from_slice(b"hello-wal");
    let ptr1 = buf1.as_ptr();
    let bytes1 = PooledWalBytes::into_bytes(buf1, &pool);
    assert_eq!(bytes1.as_ref(), b"hello-wal");
    assert_eq!(pool.pooled_len(), 0);
    drop(bytes1);
    assert_eq!(pool.pooled_len(), 1);
    assert!(pool.pooled_capacity_bytes() >= 128 * 1024);
    assert_eq!(
        sem.available_permits(),
        14,
        "128 KiB buffer must hold 2 permits"
    );

    // A tiny entry must NOT check out a much larger 128 KiB buffer? Wait:
    // min_cap = est/2, max_cap = max(256 KiB, 1.25 * est), so test with a
    // 16 MiB-equivalent cap ratio using a 512 KiB buffer vs 4 KiB estimate.
    let reused = pool.checkout(128 * 1024);
    assert_eq!(reused.len(), 0);
    assert_eq!(reused.as_ptr(), ptr1);
    assert_eq!(pool.pooled_len(), 0);
    assert_eq!(
        sem.available_permits(),
        16,
        "checkout releases idle pool permits"
    );

    // Oversized buffers exceeding `max_single_buffer_cap` are dropped instead
    // of retained in the pool.
    let huge = Vec::with_capacity(512 * 1024);
    drop(PooledWalBytes::into_bytes(huge, &pool));
    assert_eq!(pool.pooled_len(), 0);
    assert_eq!(sem.available_permits(), 16);

    // Total pooled capacity cannot exceed `max_total_pooled_bytes` (512 KiB),
    // and pressure eviction immediately releases permits back to the semaphore.
    let b1 = Vec::with_capacity(256 * 1024);
    let b2 = Vec::with_capacity(256 * 1024);
    let b3 = Vec::with_capacity(256 * 1024);
    drop(PooledWalBytes::into_bytes(b1, &pool));
    drop(PooledWalBytes::into_bytes(b2, &pool));
    drop(PooledWalBytes::into_bytes(b3, &pool));
    assert_eq!(pool.pooled_len(), 2);
    assert_eq!(
        sem.available_permits(),
        8,
        "512 KiB pooled must hold 8 permits"
    );

    pool.evict_bytes(256 * 1024);
    assert_eq!(pool.pooled_len(), 1);
    assert_eq!(sem.available_permits(), 12);

    // `clear()` releases all remaining buffers and permits, and a `Bytes`
    // outliving the pool drops cleanly via its `Weak` reference.
    pool.clear();
    assert_eq!(pool.pooled_len(), 0);
    assert_eq!(sem.available_permits(), 16);
    let surviving = PooledWalBytes::into_bytes(reused, &pool);
    drop(pool);
    drop(surviving);
    assert_eq!(sem.available_permits(), 16);
}

#[tokio::test]
async fn test_multi_shard_global_buffer_pool_bounded_and_charged() {
    use super::pipeline::{
        GLOBAL_ENCODE_POOL_MAX_BYTES, GLOBAL_WAL_ENCODE_BUFFER_POOL, GLOBAL_WAL_PIPELINE_BUDGET,
        WalFlushLoop, WalPipelineConfig, WalPipelineMemoryBudget,
    };
    use crate::dataset::mem_wal::manifest::ShardManifestStore;
    use crate::dataset::mem_wal::util::WatchableOnceCell;
    use crate::dataset::mem_wal::wal::{
        TriggerWalFlush, WalAppender, WalFlushSource, WalFlusher, WalOnlyState, WalRetryConfig,
        WriterCursors,
    };
    use crate::dataset::mem_wal::write::stats::new_shared_stats;
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    let (store, base, _) = failing_memory_store().await;
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    // ~16 MiB single-column batch (same scale as Gatekeeper's 17-shard reproducer).
    let large_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![1; 4 * 1024 * 1024]))],
    )
    .unwrap();
    let tiny_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![42]))],
    )
    .unwrap();

    // Verify 17 idle shards sequentially flushing 16 MiB entries cannot
    // accumulate unbounded retained capacity outside `GLOBAL_WAL_PIPELINE_BUDGET`.
    let mut idle_shards = Vec::new();
    for _ in 0..17 {
        let shard_id = Uuid::new_v4();
        let manifest = Arc::new(ShardManifestStore::new(
            Arc::clone(&store),
            &base,
            "pool_repro",
            shard_id,
            2,
        ));
        let (epoch, _) = manifest.claim_epoch(1).await.unwrap();
        let appender = Arc::new(WalAppender::with_claimed_epoch(
            Arc::clone(&store),
            base.clone(),
            "pool_repro",
            shard_id,
            manifest,
            epoch,
            1,
            WalRetryConfig::default(),
        ));
        let flusher = Arc::new(WalFlusher::with_cursors(
            appender,
            Arc::new(WriterCursors::new(true)),
        ));
        let queue = Arc::new(WalOnlyState::default());
        let budget =
            WalPipelineMemoryBudget::for_double_buffer(10 * 1024 * 1024, 1024 * 1024 * 1024);
        let (tx, rx) = mpsc::unbounded_channel();
        let wal_loop = WalFlushLoop::new(
            flusher,
            None,
            Some(Arc::clone(&queue)),
            WalPipelineConfig {
                flush_interval: Some(Duration::from_secs(60)),
                max_wal_buffer_size: 10 * 1024 * 1024,
                memory_budget: budget.clone(),
                max_in_flight_puts: 1,
                blob_upload_deadline: DEFAULT_BLOB_UPLOAD_DEADLINE,
                initial_next_wal_position: 1,
                fence_position: Some(1),
            },
            new_shared_stats(),
            None,
            rx,
        );
        let cancel = CancellationToken::new();
        let handle = tokio::spawn(wal_loop.run(cancel.clone()));
        queue.push(vec![large_batch.clone()]);
        let done = WatchableOnceCell::new();
        let mut reader = done.reader();
        tx.send(TriggerWalFlush {
            source: WalFlushSource::NextPending,
            end_batch_position: 1,
            done: Some(done),
        })
        .unwrap();
        tokio::time::timeout(Duration::from_secs(10), reader.await_value())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        tokio::task::yield_now().await;
        assert_eq!(budget.shard_in_flight_bytes(), 0);
        idle_shards.push((tx, cancel, handle, queue));
    }

    let retained = GLOBAL_WAL_ENCODE_BUFFER_POOL.pooled_capacity_bytes();
    assert!(
        retained <= GLOBAL_ENCODE_POOL_MAX_BYTES,
        "global pool retained {retained} bytes > cap {GLOBAL_ENCODE_POOL_MAX_BYTES}"
    );
    // Every retained byte in the global pool must hold permits from
    // `GLOBAL_WAL_PIPELINE_BUDGET` (no uncharged retention).
    let expected_min_permits = retained.div_ceil(64 * 1024);
    assert!(
        GLOBAL_WAL_PIPELINE_BUDGET.available_permits() <= 4096 - expected_min_permits,
        "retained pool bytes ({retained}) were not charged against GLOBAL_WAL_PIPELINE_BUDGET"
    );

    // A tiny write must NOT check out a 16 MiB buffer from the global pool.
    let small_buf = GLOBAL_WAL_ENCODE_BUFFER_POOL.checkout(tiny_batch.get_array_memory_size());
    assert!(
        small_buf.capacity() <= 256 * 1024,
        "tiny write unexpectedly checked out oversized buffer capacity={}",
        small_buf.capacity()
    );

    for (_tx, cancel, handle, _queue) in idle_shards {
        cancel.cancel();
        handle.await.unwrap().unwrap();
    }
    GLOBAL_WAL_ENCODE_BUFFER_POOL.clear();
}

#[test]
fn test_pool_does_not_reuse_undersized_buffer_or_exceed_per_shard_cap() {
    use super::pipeline::WalPipelineMemoryBudget;

    let mib = 1024 * 1024;
    let budget = WalPipelineMemoryBudget::with_custom_limits(60 * mib, 128 * mib);
    let pool = budget.encode_buffer_pool();

    // Case 1 (28 / 28 / 29 MiB): slice 1 returns a 28 MiB buffer to the pool;
    // slice 2 holds 28 MiB in flight; slice 3 needs 29 MiB. Slice 3 must NOT
    // check out the undersized 28 MiB buffer (which would double to 56 MiB via
    // amortized growth) and must keep total shard bytes <= 60 MiB.
    pool.checkin(Vec::with_capacity(28 * mib));
    assert_eq!(pool.pooled_len(), 1);

    let r2 = budget.reserve_primary_raw(28 * mib);
    let mut r3 = budget
        .try_reserve_speculative_raw(29 * mib)
        .expect("28 + 29 = 57 MiB fits within 60 MiB cap");
    let mut v3 = pool.checkout_for_reservation(29 * mib, &mut r3);
    assert_eq!(
        v3.capacity(),
        0,
        "29 MiB slice must not check out undersized 28 MiB pooled buffer"
    );
    assert_eq!(pool.pooled_len(), 1, "28 MiB buffer stays in pool");
    v3.reserve_exact(29 * mib);
    assert_eq!(v3.capacity(), 29 * mib);
    assert_eq!(budget.shard_in_flight_bytes(), 57 * mib);
    drop((v3, r3));

    // Case 2 (over-cap reuse headroom): a 32 MiB buffer fits 1.25 * 29 MiB and
    // is within the 32 MiB single-buffer pool cap, but 29 + 32 = 61 MiB > 60 MiB
    // per-shard cap, so checkout must reject it and leave it untouched in the pool.
    drop(r2);
    let r2b = budget.reserve_primary_raw(29 * mib);
    pool.clear();
    pool.checkin(Vec::with_capacity(32 * mib));
    assert_eq!(pool.pooled_len(), 1);
    let mut r3b = budget
        .try_reserve_speculative_raw(29 * mib)
        .expect("29 + 29 = 58 MiB fits within 60 MiB cap");
    let v3b = pool.checkout_for_reservation(29 * mib, &mut r3b);
    assert_eq!(
        v3b.capacity(),
        0,
        "checkout must reject pooled buffer whose extra headroom exceeds per-shard cap"
    );
    assert_eq!(pool.pooled_len(), 1);
    assert_eq!(budget.shard_in_flight_bytes(), 58 * mib);
    drop((v3b, r3b, r2b));
    pool.clear();
}

#[test]
fn test_reused_resident_capacity_stays_fully_charged_under_contention() {
    use super::pipeline::WalPipelineMemoryBudget;

    let mib = 1024 * 1024;
    let budget = WalPipelineMemoryBudget::with_custom_limits(64 * mib, 48 * mib);
    let sem = budget.custom_semaphore_for_test().unwrap();
    let pool = budget.encode_buffer_pool();

    // Pool holds a 24 MiB buffer (384 permits of 64 KiB).
    pool.checkin(Vec::with_capacity(24 * mib));
    assert_eq!(sem.available_permits(), 24 * 16);

    // Reserve 20 MiB (320 permits), then check out the 24 MiB buffer.
    // `checkout_for_reservation` transfers the 24 MiB permit directly into `r`
    // before dropping the 20 MiB permit, so a competing thread can NEVER grab
    // more than the remaining 24 MiB (never 28 MiB).
    let mut r = budget.try_reserve_speculative_raw(20 * mib).unwrap();
    let v = pool.checkout_for_reservation(20 * mib, &mut r);
    assert_eq!(v.capacity(), 24 * mib);
    assert_eq!(budget.shard_in_flight_bytes(), 24 * mib);
    assert_eq!(
        r.global_permit_units(),
        24 * 16,
        "reused 24 MiB buffer must carry full 24 MiB global permit charge immediately"
    );
    assert_eq!(sem.available_permits(), 24 * 16);

    // Competing acquirer cannot obtain 28 MiB (would breach 48 MiB total cap).
    assert!(
        sem.try_acquire_many(28 * 16).is_err(),
        "must not admit 28 MiB while 24 MiB reused buffer is active in 48 MiB pool"
    );
    let other = sem.try_acquire_many(24 * 16).unwrap();
    assert_eq!(sem.available_permits(), 0);
    drop(other);
    drop((v, r));
    pool.clear();
    assert_eq!(sem.available_permits(), 48 * 16);
}

#[test]
fn test_large_schema_metadata_ipc_estimate_covers_wire_size_and_permits() {
    use super::pipeline::WalPipelineMemoryBudget;

    // 1-row Int32 batch with 128 KiB non-reserved table schema metadata +
    // 32 KiB field metadata: estimate must cover the full serialized IPC wire
    // size upfront so speculative admission charges enough 64 KiB permits.
    let mut id_field = Field::new("id", DataType::Int32, false);
    id_field.set_metadata(
        [("field_blob".to_string(), "f".repeat(32 * 1024))]
            .into_iter()
            .collect(),
    );
    let schema = Arc::new(Schema::new_with_metadata(
        vec![id_field],
        [("table_blob".to_string(), "t".repeat(128 * 1024))]
            .into_iter()
            .collect(),
    ));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![42]))],
    )
    .unwrap();

    let est = estimate_ipc_bytes(std::slice::from_ref(&batch));
    let encoded = serialize_appender_batches(&[batch], 1, None, None).unwrap();
    assert!(
        est >= encoded.len(),
        "IPC estimate ({est} B) must cover 128 KiB schema + 32 KiB field metadata wire size ({} B)",
        encoded.len()
    );
    assert!(
        est >= encoded.capacity(),
        "IPC estimate ({est} B) must cover allocated Vec capacity ({} B) without unexpected doubling",
        encoded.capacity()
    );

    let budget = WalPipelineMemoryBudget::with_custom_limits(1024 * 1024, 1024 * 1024);
    let mut r = budget
        .try_reserve_speculative_raw(est)
        .expect("must admit large-metadata slice within 1 MiB budget");
    assert!(r.try_reconcile_actual_bytes(encoded.capacity()));
    assert!(
        r.global_permit_units() * (64 * 1024) >= encoded.capacity(),
        "global permits ({}) must cover full buffer capacity ({})",
        r.global_permit_units() * (64 * 1024),
        encoded.capacity()
    );
    drop(r);
}

#[test]
fn test_speculative_try_reconcile_rejects_shard_cap_and_global_exhaustion() {
    use super::pipeline::WalPipelineMemoryBudget;

    let kib = 1024;
    // 1) Per-shard cap rejection: 256 KiB per-shard cap, 1 MiB global cap.
    let shard_budget = WalPipelineMemoryBudget::with_custom_limits(256 * kib, 1024 * kib);
    let sem1 = shard_budget.custom_semaphore_for_test().unwrap();
    let mut r1 = shard_budget
        .try_reserve_speculative_raw(64 * kib)
        .expect("64 KiB fits in 256 KiB per-shard cap");
    assert!(
        !r1.try_reconcile_actual_bytes(320 * kib),
        "speculative reconciliation must reject growth beyond per-shard cap"
    );
    assert_eq!(shard_budget.shard_in_flight_bytes(), 64 * kib);
    assert_eq!(r1.global_permit_units(), 1);
    drop(r1);
    assert_eq!(shard_budget.shard_in_flight_bytes(), 0);
    assert_eq!(sem1.available_permits(), 16);

    // 2) Global semaphore exhaustion rejection: 1 MiB per-shard cap, 256 KiB global cap.
    let global_budget = WalPipelineMemoryBudget::with_custom_limits(1024 * kib, 256 * kib);
    let sem2 = global_budget.custom_semaphore_for_test().unwrap();
    let mut r2 = global_budget
        .try_reserve_speculative_raw(64 * kib)
        .expect("1 permit reserved");
    // Competing shards hold the remaining 3 permits (192 KiB).
    let competing = sem2.try_acquire_many(3).unwrap();
    assert_eq!(sem2.available_permits(), 0);
    assert!(
        !r2.try_reconcile_actual_bytes(192 * kib),
        "speculative reconciliation must reject growth when global permits are exhausted"
    );
    // Shard byte charge must be cleanly rolled back to 64 KiB (no leak, no uncharged growth).
    assert_eq!(global_budget.shard_in_flight_bytes(), 64 * kib);
    assert_eq!(r2.global_permit_units(), 1);
    drop(r2);
    drop(competing);
    assert_eq!(global_budget.shard_in_flight_bytes(), 0);
    assert_eq!(sem2.available_permits(), 4);
}

// =========================================================================
// Stage B (ENT-5633): Pipelined In-Flight Concurrent WAL PUT Fault-Injection
// =========================================================================

#[tokio::test]
async fn test_pipelined_k4_out_of_order_completion_advances_contiguous_prefix_only() {
    let (store, base, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_k4_ooo";
    let manifest_store = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        dir_id,
        shard_id,
        2,
    ));
    let (epoch, _) = manifest_store.claim_epoch(1).await.unwrap();
    let appender = Arc::new(WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        dir_id,
        shard_id,
        Arc::clone(&manifest_store),
        epoch,
        1,
        WalRetryConfig::default(),
    ));
    let flusher = Arc::new(WalFlusher::with_cursors(
        appender,
        Arc::new(WriterCursors::new(true)),
    ));
    let wal_only = Arc::new(WalOnlyState::default());

    let schema = test_schema();
    let b1 = make_batch(&schema, 0, 32, 512);
    let b2 = make_batch(&schema, 32, 32, 512);
    let b3 = make_batch(&schema, 64, 32, 512);
    let batch_bytes = b1.get_array_memory_size();

    // Hold PUT #1 while allowing PUT #2 and PUT #3 to complete out of order.
    let wal_entry_1 = shard_wal_path(&base, dir_id, &shard_id).join(wal_entry_filename(1));
    let wal_entry_2 = shard_wal_path(&base, dir_id, &shard_id).join(wal_entry_filename(2));
    let wal_entry_3 = shard_wal_path(&base, dir_id, &shard_id).join(wal_entry_filename(3));
    let (entered_put1, release_put1) = controls.hold_next_put(wal_entry_1);

    let (tx, rx) = mpsc::unbounded_channel();
    let max_in_flight_seen = Arc::new(AtomicUsize::new(0));
    let budget = WalPipelineMemoryBudget::with_custom_limits(16 * 1024 * 1024, 64 * 1024 * 1024);
    let wal_loop = WalFlushLoop::new(
        Arc::clone(&flusher),
        None,
        Some(Arc::clone(&wal_only)),
        WalPipelineConfig {
            flush_interval: None,
            max_wal_buffer_size: batch_bytes,
            max_in_flight_puts: 4,
            blob_upload_deadline: DEFAULT_BLOB_UPLOAD_DEADLINE,
            fence_position: None,
            initial_next_wal_position: 1,
            memory_budget: budget.clone(),
        },
        new_shared_stats(),
        None,
        rx,
    )
    .with_max_in_flight_tracker(Arc::clone(&max_in_flight_seen));

    let cancel = CancellationToken::new();
    let handle = tokio::spawn(wal_loop.run(cancel.clone()));

    wal_only.push(vec![b1]);
    wal_only.push(vec![b2]);
    wal_only.push(vec![b3]);

    let done = WatchableOnceCell::new();
    let mut done_reader = done.reader();
    tx.send(TriggerWalFlush {
        source: WalFlushSource::WalOnly {
            state: Arc::clone(&wal_only),
        },
        end_batch_position: 3,
        done: Some(done),
    })
    .unwrap();

    tokio::time::timeout(Duration::from_secs(5), entered_put1)
        .await
        .expect("PUT #1 should start")
        .unwrap();

    // Wait until PUT #2 and PUT #3 have both landed on object storage while
    // PUT #1 is still held!
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while store.stat(&wal_entry_2).await.is_err() || store.stat(&wal_entry_3).await.is_err() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "PUT #2 and PUT #3 must run concurrently and land while PUT #1 is held"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    assert!(
        max_in_flight_seen.load(Ordering::Relaxed) >= 2,
        "expected >= 2 concurrent in-flight PUTs, saw {}",
        max_in_flight_seen.load(Ordering::Relaxed)
    );
    // CRITICAL: durability watermark MUST remain 0 while pos=1 is still open!
    assert_eq!(
        flusher.durable(),
        0,
        "durable watermark must never advance past an uncommitted gap"
    );
    assert_eq!(
        wal_only.batch_count(),
        3,
        "WalOnlyState must not drain ahead of contiguous prefix commit"
    );

    // Release PUT #1 -> contiguous prefix [1, 2, 3] commits atomically.
    release_put1.send(()).unwrap();
    let res = tokio::time::timeout(Duration::from_secs(5), done_reader.await_value())
        .await
        .expect("all 3 slots should commit contiguously once PUT #1 releases")
        .unwrap()
        .unwrap();
    assert_eq!(res.entry.unwrap().position, 3);
    assert_eq!(flusher.durable(), 3);
    assert_eq!(wal_only.batch_count(), 0);
    assert_eq!(budget.shard_in_flight_bytes(), 0);

    // Verify all 96 rows replay in exact ascending order across positions 1..=3.
    let tailer = WalTailer::new(store, base, dir_id, shard_id);
    let mut ids: Vec<i32> = Vec::new();
    for pos in 1..=3 {
        let entry = tailer.read_entry(pos).await.unwrap().unwrap();
        for batch in entry.batches {
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            ids.extend(col.values());
        }
    }
    assert_eq!(ids, (0..96).collect::<Vec<i32>>());

    cancel.cancel();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_pipelined_middle_slot_failure_poisons_and_never_advances_past_gap() {
    let (store, base, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_k4_gap_poison";
    let manifest_store = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        dir_id,
        shard_id,
        2,
    ));
    let (epoch, _) = manifest_store.claim_epoch(1).await.unwrap();
    let appender = Arc::new(WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        dir_id,
        shard_id,
        Arc::clone(&manifest_store),
        epoch,
        1,
        WalRetryConfig {
            max_retries: 0,
            base_delay: Duration::from_millis(1),
        },
    ));
    let flusher = Arc::new(WalFlusher::with_cursors(
        appender,
        Arc::new(WriterCursors::new(true)),
    ));
    let wal_only = Arc::new(WalOnlyState::default());

    let schema = test_schema();
    let b1 = make_batch(&schema, 0, 16, 256);
    let b2 = make_batch(&schema, 16, 16, 256);
    let b3 = make_batch(&schema, 32, 16, 256);
    let batch_bytes = b1.get_array_memory_size();

    // Inject permanent failure specifically on WAL entry #2 while #1 and #3 succeed.
    let entry_2_name = wal_entry_filename(2);
    controls.fail_writes_under(&entry_2_name);

    let (tx, rx) = mpsc::unbounded_channel();
    let wal_loop = WalFlushLoop::new(
        Arc::clone(&flusher),
        None,
        Some(Arc::clone(&wal_only)),
        WalPipelineConfig {
            flush_interval: None,
            max_wal_buffer_size: batch_bytes,
            max_in_flight_puts: 4,
            blob_upload_deadline: DEFAULT_BLOB_UPLOAD_DEADLINE,
            fence_position: None,
            initial_next_wal_position: 1,
            memory_budget: WalPipelineMemoryBudget::with_custom_limits(
                16 * 1024 * 1024,
                64 * 1024 * 1024,
            ),
        },
        new_shared_stats(),
        None,
        rx,
    );

    let cancel = CancellationToken::new();
    let handle = tokio::spawn(wal_loop.run(cancel.clone()));

    wal_only.push(vec![b1]);
    wal_only.push(vec![b2]);
    wal_only.push(vec![b3]);

    let done = WatchableOnceCell::new();
    let mut done_reader = done.reader();
    tx.send(TriggerWalFlush {
        source: WalFlushSource::WalOnly {
            state: Arc::clone(&wal_only),
        },
        end_batch_position: 3,
        done: Some(done),
    })
    .unwrap();

    let res = tokio::time::timeout(Duration::from_secs(5), done_reader.await_value())
        .await
        .expect("gap failure must wake done waiter with terminal poison error")
        .unwrap();
    assert!(res.is_err(), "done waiter must fail on middle-slot gap");
    assert!(
        flusher.check_poisoned().is_err(),
        "writer must be terminally poisoned after middle-slot gap failure"
    );
    // Durable watermark may be 0 or 1 (if pos=1 completed before pos=2 failed),
    // but MUST NEVER reach 2 or 3!
    assert!(
        flusher.durable() <= 1,
        "durable watermark ({}) must NEVER advance past failed gap slot #2",
        flusher.durable()
    );

    cancel.cancel();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_crash_replay_skips_post_gap_orphan_and_multi_gap_bridges_cleanly() {
    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_multi_gap_replay";
    let schema = test_schema();

    // Step 1: Manually simulate crashed pipelined W1 (epoch 1) leaving:
    //   pos=1 (acked: id=1 -> "v1")
    //   pos=2 (MISSING — gap #1)
    //   pos=3 (MISSING — gap #2)
    //   pos=4 (ORPHAN epoch 1: id=1 -> "stale_orphan", id=99 -> "orphan_only")
    let manifest_store = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        dir_id,
        shard_id,
        2,
    ));
    let (epoch1, _) = manifest_store.claim_epoch(0).await.unwrap();
    assert_eq!(epoch1, 1);

    let appender1 = WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        dir_id,
        shard_id,
        Arc::clone(&manifest_store),
        epoch1,
        1,
        WalRetryConfig::default(),
    );
    let b_pos1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(StringArray::from(vec!["v1"])),
        ],
    )
    .unwrap();
    let b_orphan = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 99])),
            Arc::new(StringArray::from(vec!["stale_orphan", "orphan_only"])),
        ],
    )
    .unwrap();
    let bytes1 = bytes::Bytes::from(
        serialize_pipelined_appender_batches(&[b_pos1], epoch1, Some(1), None).unwrap(),
    );
    let bytes4 = bytes::Bytes::from(
        serialize_pipelined_appender_batches(&[b_orphan], epoch1, Some(1), None).unwrap(),
    );
    appender1
        .put_encoded_at_position(1, bytes1, 1, 1, false, None)
        .await
        .unwrap();
    appender1
        .put_encoded_at_position(4, bytes4, 1, 2, false, None)
        .await
        .unwrap();

    // Step 2: W2 (epoch 2) opens -> must write primary sentinel at pos=2,
    // bridge empty pos=3, and seal closing sentinel at pos=5 (past orphan at 4),
    // replaying ONLY pos=1 (1 row: id=1 -> "v1", NO id=99!).
    let config = ShardWriterConfig {
        shard_id,
        dir_id: dir_id.to_string(),
        durable_write: true,
        max_wal_flush_interval: Some(Duration::from_millis(20)),
        max_wal_buffer_size: 1024,
        ..Default::default()
    };
    let writer2 = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        config.clone(),
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();
    assert_eq!(writer2.epoch(), 2);
    assert_eq!(
        writer2.memtable_stats().await.unwrap().row_count,
        1,
        "W2 must replay only pos=1 and skip post-gap orphan at pos=4"
    );

    // Verify pos=2 (p_fence), pos=3 (bridge), and pos=5 (p_tail) all exist with epoch 2.
    let tailer = WalTailer::new(Arc::clone(&store), base.clone(), dir_id, shard_id);
    for sentinel_pos in [2u64, 3, 5] {
        let s = tailer
            .read_entry(sentinel_pos)
            .await
            .unwrap()
            .unwrap_or_else(|| panic!("expected epoch-2 sentinel at pos={sentinel_pos}"));
        assert_eq!(s.writer_epoch, 2);
        assert!(s.batches.is_empty());
    }

    // Step 3: W2 writes a durable row (id=2 -> "w2_durable") at pos=6 and
    // CRASHES (abort) BEFORE flushing an SSTable (`replay_after == 0`).
    let b_w2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![2])),
            Arc::new(StringArray::from(vec!["w2_durable"])),
        ],
    )
    .unwrap();
    writer2.put(vec![b_w2]).await.unwrap();
    let entry6 = tailer.read_entry(6).await.unwrap().unwrap();
    assert_eq!(entry6.writer_epoch, 2);
    assert!(
        !entry6.pipelined,
        "Phase-1 default K=1 writer must emit canonical non-pipelined writer_epoch"
    );
    writer2.abort().await.unwrap();

    // Step 4: W3 (epoch 3) reopens from replay_after == 0! Because pos=3 was
    // bridged and epoch-monotonic replay skips pos=4 (epoch 1 < max_seen 2),
    // W3 MUST recover BOTH pos=1 (id=1) AND pos=6 (id=2) while STILL skipping
    // pos=4's orphan (id=99 / "stale_orphan")!
    let writer3 = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        config,
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();
    assert_eq!(writer3.epoch(), 3);
    assert_eq!(
        writer3.memtable_stats().await.unwrap().row_count,
        2,
        "W3 must recover W1 pos=1 and W2 pos=6 while skipping W1 orphan pos=4"
    );
    writer3.close().await.unwrap();

    // After W3 closes cleanly, manifest.replay_after_wal_entry_position must be
    // >= 7 (past every orphan so GC / disable_rte / shard_is_empty see clean tip).
    let final_manifest = manifest_store.refresh_latest().await.unwrap().unwrap();
    assert!(
        final_manifest.replay_after_wal_entry_position >= 7,
        "expected replay_after >= 7 after close, got {}",
        final_manifest.replay_after_wal_entry_position
    );
}

#[tokio::test]
async fn test_zone1_serial_skips_late_orphan_and_zone2_conflict_self_poisons() {
    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_zone1_zone2";
    let manifest_store = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        dir_id,
        shard_id,
        2,
    ));
    let (epoch1, _) = manifest_store.claim_epoch(1).await.unwrap();
    let (epoch2, _) = manifest_store.claim_epoch(1).await.unwrap();
    assert_eq!(epoch2, 2);

    let schema = test_schema();
    // Pre-place an epoch-1 late orphan at pos=3 inside W2's Zone 1 (p_fence = 2,
    // Zone 1 = [3..6)).
    let appender1 = WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        dir_id,
        shard_id,
        Arc::clone(&manifest_store),
        epoch1,
        1,
        WalRetryConfig::default(),
    );
    let orphan_bytes = bytes::Bytes::from(
        serialize_appender_batches(&[make_batch(&schema, 900, 1, 16)], epoch1, None, None).unwrap(),
    );
    appender1
        .put_encoded_at_position(3, orphan_bytes, 1, 1, false, None)
        .await
        .unwrap();

    // W2 runs WalFlushLoop starting at next_pos = 3 with fence_position = Some(2).
    let appender2 = Arc::new(WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        dir_id,
        shard_id,
        Arc::clone(&manifest_store),
        epoch2,
        3,
        WalRetryConfig::default(),
    ));
    let flusher = Arc::new(WalFlusher::with_cursors(
        Arc::clone(&appender2),
        Arc::new(WriterCursors::new(true)),
    ));
    let wal_only = Arc::new(WalOnlyState::default());

    let (tx, rx) = mpsc::unbounded_channel();
    let wal_loop = WalFlushLoop::new(
        Arc::clone(&flusher),
        None,
        Some(Arc::clone(&wal_only)),
        WalPipelineConfig {
            flush_interval: None,
            max_wal_buffer_size: 1024,
            max_in_flight_puts: 4,
            blob_upload_deadline: DEFAULT_BLOB_UPLOAD_DEADLINE,
            fence_position: Some(2),
            initial_next_wal_position: 3,
            memory_budget: WalPipelineMemoryBudget::with_custom_limits(
                16 * 1024 * 1024,
                64 * 1024 * 1024,
            ),
        },
        new_shared_stats(),
        None,
        rx,
    );
    let cancel = CancellationToken::new();
    let handle = tokio::spawn(wal_loop.run(cancel.clone()));

    // Zone-1 write hits AlreadyExists at pos=3, checks fencing (passes), skips
    // to pos=4, and advances cursors cleanly.
    wal_only.push(vec![make_batch(&schema, 1, 4, 32)]);
    let done1 = WatchableOnceCell::new();
    let mut reader1 = done1.reader();
    tx.send(TriggerWalFlush {
        source: WalFlushSource::WalOnly {
            state: Arc::clone(&wal_only),
        },
        end_batch_position: 1,
        done: Some(done1),
    })
    .unwrap();
    let res1 = tokio::time::timeout(Duration::from_secs(5), reader1.await_value())
        .await
        .expect("Zone-1 write must skip late orphan at pos=3")
        .unwrap()
        .unwrap();
    assert_eq!(res1.entry.unwrap().position, 4);
    let tailer = WalTailer::new(Arc::clone(&store), base.clone(), dir_id, shard_id);
    assert!(
        tailer.read_entry(4).await.unwrap().unwrap().pipelined,
        "K=4 pipelined WalFlushLoop must emit leading-zero pipelined writer_epoch"
    );

    // Next Zone-1 write lands at pos=5 (crossing into Zone 2 at next_pos = 6).
    wal_only.push(vec![make_batch(&schema, 10, 4, 32)]);
    let done2 = WatchableOnceCell::new();
    let mut reader2 = done2.reader();
    tx.send(TriggerWalFlush {
        source: WalFlushSource::WalOnly {
            state: Arc::clone(&wal_only),
        },
        end_batch_position: 2,
        done: Some(done2),
    })
    .unwrap();
    let res2 = tokio::time::timeout(Duration::from_secs(5), reader2.await_value())
        .await
        .expect("second Zone-1 write must land at pos=5")
        .unwrap()
        .unwrap();
    assert_eq!(res2.entry.unwrap().position, 5);

    // Now pre-occupy Zone-2 slot pos=6 WITHOUT bumping manifest epoch.
    let conflict_bytes = bytes::Bytes::from(
        serialize_appender_batches(&[make_batch(&schema, 901, 1, 16)], epoch1, None, None).unwrap(),
    );
    appender1
        .put_encoded_at_position(6, conflict_bytes, 1, 1, false, None)
        .await
        .unwrap();

    // Zone-2 write at pos=6 MUST self-poison instead of skipping!
    wal_only.push(vec![make_batch(&schema, 20, 4, 32)]);
    let done3 = WatchableOnceCell::new();
    let mut reader3 = done3.reader();
    tx.send(TriggerWalFlush {
        source: WalFlushSource::WalOnly {
            state: Arc::clone(&wal_only),
        },
        end_batch_position: 3,
        done: Some(done3),
    })
    .unwrap();
    let res3 = tokio::time::timeout(Duration::from_secs(5), reader3.await_value())
        .await
        .expect("Zone-2 conflict must wake waiter with poison error")
        .unwrap();
    assert!(
        res3.is_err(),
        "Zone-2 unexpected conflict must self-poison the writer"
    );
    assert!(flusher.check_poisoned().is_err());

    cancel.cancel();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_stale_writer_cannot_inject_fence_sentinel_into_successor_zone2() {
    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_stale_sentinel";
    let schema = test_schema();

    // Stale W2 claims epoch 2 and caches epoch=2 on its manifest_store, then
    // pauses BEFORE calling `write_fence_sentinel_with_tail`.
    let manifest_store_w2 = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        dir_id,
        shard_id,
        2,
    ));
    let _ = manifest_store_w2.claim_epoch(0).await.unwrap(); // epoch 1
    let (epoch2, _) = manifest_store_w2.claim_epoch(0).await.unwrap(); // epoch 2 (cached!)
    assert_eq!(epoch2, 2);

    // Successor W3 claims epoch 3, writes its fence sentinel + data.
    let w3 = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        ShardWriterConfig {
            shard_id,
            dir_id: dir_id.to_string(),
            durable_write: true,
            max_wal_flush_interval: Some(Duration::from_millis(20)),
            ..Default::default()
        },
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();
    assert_eq!(w3.epoch(), 3);
    w3.put(vec![make_batch(&schema, 1, 4, 32)]).await.unwrap();

    // Stale W2 wakes up and attempts `write_fence_sentinel_with_tail` using its
    // stale cached manifest_store -> uncached `refresh_latest()` + pre-PUT
    // `check_fenced()` MUST immediately fail with `Error::Fenced`!
    let stale_appender = WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        dir_id,
        shard_id,
        manifest_store_w2,
        epoch2,
        1,
        WalRetryConfig::default(),
    );
    let err = stale_appender
        .write_fence_sentinel_with_tail()
        .await
        .unwrap_err();
    assert!(
        err.fence_reason().is_some(),
        "stale writer must be fenced during sentinel write, got: {err}"
    );

    w3.close().await.unwrap();
}

#[tokio::test]
async fn test_replay_boundary_seed_fallback_when_gc_prunes_replay_after() {
    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_gc_boundary";
    let schema = test_schema();

    let manifest_store = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        dir_id,
        shard_id,
        2,
    ));
    let (epoch1, _) = manifest_store.claim_epoch(0).await.unwrap();
    let (epoch2, _) = manifest_store.claim_epoch(0).await.unwrap();

    // Place preserved epoch-2 sentinel at pos=2, leave pos=3 (`replay_after`)
    // deleted (simulating custom GC pruning `<= replay_after`), and leave a
    // lower-epoch orphan (epoch 1) at pos=4.
    let appender2 = WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        dir_id,
        shard_id,
        Arc::clone(&manifest_store),
        epoch2,
        2,
        WalRetryConfig::default(),
    );
    appender2.seed_next_position(2).await;
    appender2.write_fence_sentinel().await.unwrap();

    let appender1 = WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        dir_id,
        shard_id,
        Arc::clone(&manifest_store),
        epoch1,
        4,
        WalRetryConfig::default(),
    );
    let orphan4 = bytes::Bytes::from(
        serialize_pipelined_appender_batches(
            &[make_batch(&schema, 777, 1, 16)],
            epoch1,
            Some(2),
            None,
        )
        .unwrap(),
    );
    appender1
        .put_encoded_at_position(4, orphan4, 1, 1, false, None)
        .await
        .unwrap();

    // Stamp manifest `replay_after = 3` (pointing at the GC'd slot 3).
    manifest_store
        .commit_update(epoch2, |current| lance_index::mem_wal::ShardManifest {
            version: current.next_version(),
            replay_after_wal_entry_position: 3,
            wal_entry_position_last_seen: 3,
            ..current.clone()
        })
        .await
        .unwrap();

    // W3 (epoch 3) opens: boundary read at pos=3 returns None -> falls back to
    // preserved epoch-2 sentinel at pos=2 -> seeds max_seen_epoch = 2 -> skips
    // lower-epoch orphan at pos=4!
    let w3 = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        ShardWriterConfig {
            shard_id,
            dir_id: dir_id.to_string(),
            durable_write: true,
            max_wal_flush_interval: Some(Duration::from_millis(20)),
            ..Default::default()
        },
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();
    assert_eq!(w3.epoch(), 3);
    assert_eq!(
        w3.memtable_stats().await.unwrap().row_count,
        0,
        "boundary fallback must seed max_seen_epoch=2 from sentinel at pos=2 and skip epoch-1 orphan at pos=4"
    );
    w3.close().await.unwrap();
}

#[tokio::test]
async fn test_standalone_wal_appender_bridges_crash_gaps_before_append() {
    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_standalone_gap";
    let schema = test_schema();

    // Epoch 1 claims shard, writes pos=1 (acked), crashes leaving gap at pos=2
    // and unacked epoch-1 orphan at pos=3.
    let m1 = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        dir_id,
        shard_id,
        2,
    ));
    let (epoch1, _) = m1.claim_epoch(1).await.unwrap();
    assert_eq!(epoch1, 1);
    let a1 = WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        dir_id,
        shard_id,
        Arc::clone(&m1),
        epoch1,
        1,
        WalRetryConfig::default(),
    );
    let b1 = make_batch(&schema, 0, 8, 64);
    let b3_orphan = make_batch(&schema, 100, 8, 64);
    let d1 = bytes::Bytes::from(
        serialize_pipelined_appender_batches(&[b1], epoch1, Some(1), None).unwrap(),
    );
    let d3 = bytes::Bytes::from(
        serialize_pipelined_appender_batches(&[b3_orphan], epoch1, Some(1), None).unwrap(),
    );
    a1.put_encoded_at_position(1, d1, 1, 8, false, None)
        .await
        .unwrap();
    a1.put_encoded_at_position(3, d3, 1, 8, false, None)
        .await
        .unwrap();

    // Standalone `WalAppender::open()` claims epoch 2 and appends acknowledged
    // data without explicitly calling `write_fence_sentinel`. It must bridge
    // the gap at pos=2 and seal past orphan pos=3 before appending data so a
    // subsequent `ShardWriter` takeover replays its acknowledged write and
    // still skips the epoch-1 orphan at pos=3.
    let a2 = WalAppender::open(Arc::clone(&store), base.clone(), dir_id, shard_id, 0)
        .await
        .unwrap();
    assert_eq!(a2.writer_epoch(), 2);
    let b_ack = make_batch(&schema, 200, 8, 64);
    let appended = a2.append(vec![b_ack]).await.unwrap();
    assert_eq!(
        appended.entry_position, 5,
        "standalone WalAppender must bridge pos=2, seal pos=4, and land data at pos=5"
    );

    // Epoch 3 `ShardWriter` takes over: must replay pos=1 (8 rows) + pos=5 (8 rows)
    // = 16 rows and skip epoch-1 orphan at pos=3.
    let w3 = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        ShardWriterConfig {
            shard_id,
            dir_id: dir_id.to_string(),
            durable_write: true,
            max_wal_flush_interval: Some(Duration::from_millis(20)),
            ..Default::default()
        },
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();
    assert_eq!(w3.epoch(), 3);
    assert_eq!(
        w3.memtable_stats().await.unwrap().row_count,
        16,
        "ShardWriter takeover must replay pos=1 + standalone WalAppender pos=5 and skip pos=3 orphan"
    );
    w3.close().await.unwrap();
}

#[tokio::test]
async fn test_put_encoded_at_position_lost_ack_transient_fence_read_recovers_without_duplicate() {
    use crate::dataset::mem_wal::util::{manifest_filename, shard_manifest_path};

    let (store, base, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let appender = WalAppender::open(Arc::clone(&store), base.clone(), "", shard_id, 0)
        .await
        .unwrap();
    let schema = test_schema();
    let batch = make_batch(&schema, 1, 4, 32);
    let wal_data = bytes::Bytes::from(
        serialize_appender_batches(&[batch], appender.writer_epoch(), Some(1), None).unwrap(),
    );

    // First WAL PUT lands on the store but returns a transient I/O error (lost ack),
    // and the immediate `check_fenced()` manifest read ALSO fails transiently.
    controls.set_lost_ack(true);
    controls.fail_wal_puts(1);
    let manifest_path = shard_manifest_path(&base, "", &shard_id).join(manifest_filename(1));
    let (read_started, resume_read) = controls.hold_next_full_get(manifest_path);

    let (result, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(
            appender.put_encoded_at_position(1, wal_data, 1, 4, true, None),
            async {
                read_started.await.unwrap();
                // Fail the manifest read transiently while `check_fenced()` runs.
                resume_read.send(true).unwrap();
            }
        )
    })
    .await
    .unwrap();

    let recovered = result
        .expect("lost-ack PUT must recover cleanly in-place despite transient fence read error");
    assert_eq!(
        recovered.entry_position, 1,
        "must recover the landed entry at pos=1 instead of advancing to pos=2 and duplicating"
    );
    let tailer = WalTailer::new(store, base, "", shard_id);
    assert!(tailer.read_entry(1).await.unwrap().is_some());
    assert!(
        tailer.read_entry(2).await.unwrap().is_none(),
        "no duplicate WAL entry may be written at pos=2"
    );
}

#[tokio::test]
async fn test_put_encoded_at_position_lost_ack_transient_verify_epoch_fails_closed() {
    use crate::dataset::mem_wal::util::{manifest_filename, shard_manifest_path};

    let (store, base, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let appender = WalAppender::open(Arc::clone(&store), base.clone(), "", shard_id, 0)
        .await
        .unwrap();
    let schema = test_schema();
    let batch = make_batch(&schema, 1, 4, 32);
    let wal_data = bytes::Bytes::from(
        serialize_appender_batches(&[batch], appender.writer_epoch(), Some(1), None).unwrap(),
    );

    // First WAL PUT is a lost ack; first `check_fenced()` succeeds, then the
    // retry hits `AlreadyExists` and `verify_writer_epoch()` hits a manifest
    // read error, which must fail closed as terminal `PersistenceFailure` so no
    // rollback/duplicate can occur.
    controls.set_lost_ack(true);
    controls.fail_wal_puts(1);
    let manifest_path = shard_manifest_path(&base, "", &shard_id).join(manifest_filename(1));
    let wal_path = appender.wal_entry_path(1);
    let (wal_get_started, resume_wal_get) = controls.hold_next_full_get(wal_path);

    let (result, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(
            appender.put_encoded_at_position(1, wal_data, 1, 4, true, None),
            async {
                // Wait until retry enters `wal_entry_matches` on `AlreadyExists`.
                wal_get_started.await.unwrap();
                // Arm a transient manifest read failure right before `verify_writer_epoch`.
                let (manifest_started, resume_manifest) =
                    controls.hold_next_full_get(manifest_path);
                resume_wal_get.send(false).unwrap();
                manifest_started.await.unwrap();
                resume_manifest.send(true).unwrap();
            }
        )
    })
    .await
    .unwrap();

    let err = result.unwrap_err();
    assert_eq!(
        err.fence_reason(),
        Some(lance_core::FenceReason::PersistenceFailure),
        "manifest read failure during verify_writer_epoch must fail closed as terminal PersistenceFailure, got: {err}"
    );
    let tailer = WalTailer::new(store, base, "", shard_id);
    assert!(tailer.read_entry(1).await.unwrap().is_some());
    assert!(tailer.read_entry(2).await.unwrap().is_none());
}

#[tokio::test]
async fn test_put_encoded_at_position_lost_ack_transient_fence_read_poisons_with_zero_retries() {
    use crate::dataset::mem_wal::util::{manifest_filename, shard_manifest_path};

    let (store, base, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let manifest_store = Arc::new(ShardManifestStore::new(
        Arc::clone(&store),
        &base,
        "",
        shard_id,
        0,
    ));
    let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();
    let appender = WalAppender::with_claimed_epoch(
        Arc::clone(&store),
        base.clone(),
        "",
        shard_id,
        manifest_store,
        epoch,
        1,
        WalRetryConfig {
            max_retries: 0,
            base_delay: Duration::from_millis(1),
        },
    );
    let schema = test_schema();
    let batch = make_batch(&schema, 1, 4, 32);
    let wal_data = bytes::Bytes::from(
        serialize_appender_batches(&[batch], appender.writer_epoch(), Some(1), None).unwrap(),
    );

    controls.set_lost_ack(true);
    controls.fail_wal_puts(1);
    let manifest_path = shard_manifest_path(&base, "", &shard_id).join(manifest_filename(1));
    let (read_started, resume_read) = controls.hold_next_full_get(manifest_path);

    let (result, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(
            appender.put_encoded_at_position(1, wal_data, 1, 4, true, None),
            async {
                read_started.await.unwrap();
                resume_read.send(true).unwrap();
            }
        )
    })
    .await
    .unwrap();

    let err = result.unwrap_err();
    assert_eq!(
        err.fence_reason(),
        Some(lance_core::FenceReason::PersistenceFailure),
        "lost-ack PUT + transient fence read with max_retries=0 must fail closed as terminal WriterPoisoned, got: {err}"
    );
    let tailer = WalTailer::new(store, base, "", shard_id);
    assert!(tailer.read_entry(1).await.unwrap().is_some());
    assert!(tailer.read_entry(2).await.unwrap().is_none());
}

#[tokio::test]
async fn test_standalone_wal_appender_fences_after_discovery_if_successor_wrote_sentinel() {
    use crate::dataset::mem_wal::util::{manifest_filename, shard_manifest_path};

    let (store, base, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let schema = test_schema();

    // Stale standalone `WalAppender` claims epoch 1 with `Undiscovered` position.
    let stale_a1 = WalAppender::open(Arc::clone(&store), base.clone(), "", shard_id, 0)
        .await
        .unwrap();
    assert_eq!(stale_a1.writer_epoch(), 1);

    // Pause `stale_a1` inside `discover_fence_position`'s `refresh_latest()`
    // right after it listed `manifest_v1` and begins reading `manifest_v1`.
    let manifest_v1 = shard_manifest_path(&base, "", &shard_id).join(manifest_filename(1));
    let (v1_get_started, resume_v1_get) = controls.hold_next_full_get(manifest_v1);
    let batch = make_batch(&schema, 1, 4, 32);

    let (append_res, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(stale_a1.append(vec![batch]), async {
            v1_get_started.await.unwrap();
            // While `stale_a1` still holds a snapshot of epoch 1, successor
            // `a2` claims epoch 2 and places its fence sentinel at pos=1.
            let successor_a2 = WalAppender::open(Arc::clone(&store), base.clone(), "", shard_id, 0)
                .await
                .unwrap();
            assert_eq!(successor_a2.writer_epoch(), 2);
            let fence_pos = successor_a2.write_fence_sentinel().await.unwrap();
            assert_eq!(fence_pos, 1);
            // Resume `stale_a1`: it reads `manifest_v1` (epoch 1), scans WAL,
            // sees pos=1 occupied by `successor_a2`, gets `first_gap = 2`,
            // and MUST run post-discovery `check_fenced()` before returning 2.
            resume_v1_get.send(false).unwrap();
        })
    })
    .await
    .unwrap();

    let err = append_res.expect_err(
        "stale standalone WalAppender must be fenced after discovery instead of writing epoch-1 data at pos=2 past an epoch-2 sentinel",
    );
    assert_eq!(
        err.fence_reason(),
        Some(lance_core::FenceReason::PeerClaimedEpoch),
        "expected PeerClaimedEpoch, got: {err}"
    );
    let tailer = WalTailer::new(store, base, "", shard_id);
    assert!(tailer.read_entry(1).await.unwrap().is_some());
    assert!(
        tailer.read_entry(2).await.unwrap().is_none(),
        "stale epoch-1 writer must not land an entry at pos=2 beyond epoch-2 sentinel"
    );
}

#[tokio::test]
async fn test_replay_boundary_fallback_uses_maximum_surviving_epoch_not_highest_position() {
    use lance_index::mem_wal::ShardManifest;

    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_max_anchor";
    let schema = test_schema();
    let manifest_store = ShardManifestStore::new(Arc::clone(&store), &base, dir_id, shard_id, 0);

    // Epoch 1 claims shard, then Epoch 2 claims shard.
    let (epoch1, _) = manifest_store.claim_epoch(0).await.unwrap();
    let (epoch2, _) = manifest_store.claim_epoch(0).await.unwrap();
    assert_eq!((epoch1, epoch2), (1, 2));

    let wal_dir = shard_wal_path(&base, dir_id, &shard_id);
    // Construct the exact custom-GC fallback state:
    // - pos 1: epoch-2 fence sentinel (preserved by GC)
    // - pos 2: late epoch-1 orphan (higher surviving position <= replay_after, lower epoch!)
    // - pos 3: GC-pruned epoch-2 boundary (missing; manifest.replay_after = 3)
    // - pos 4: late epoch-1 orphan (must be skipped because max surviving epoch <= 3 is 2)
    let p1_sentinel = super::serialize_fence_sentinel(epoch2).unwrap();
    store
        .put(&wal_dir.clone().join(wal_entry_filename(1)), &p1_sentinel)
        .await
        .unwrap();

    let b2 = make_batch(&schema, 10, 4, 32);
    let p2_orphan = serialize_pipelined_appender_batches(&[b2], epoch1, Some(1), None).unwrap();
    store
        .put(&wal_dir.clone().join(wal_entry_filename(2)), &p2_orphan)
        .await
        .unwrap();

    let b4 = make_batch(&schema, 20, 4, 32);
    let p4_orphan = serialize_pipelined_appender_batches(&[b4], epoch1, Some(1), None).unwrap();
    store
        .put(&wal_dir.clone().join(wal_entry_filename(4)), &p4_orphan)
        .await
        .unwrap();

    manifest_store
        .commit_update(epoch2, |current| ShardManifest {
            version: current.next_version(),
            replay_after_wal_entry_position: 3,
            wal_entry_position_last_seen: 3,
            ..current.clone()
        })
        .await
        .unwrap();

    // Epoch 3 opens: pos=3 is missing so fallback scans <= 3 ({2, 1}), MUST
    // seed `max_seen_epoch = max(1, 2) = 2`, and MUST skip epoch-1 orphan at pos=4.
    let w3 = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        ShardWriterConfig {
            shard_id,
            dir_id: dir_id.to_string(),
            durable_write: true,
            max_wal_flush_interval: Some(Duration::from_millis(20)),
            ..Default::default()
        },
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();
    assert_eq!(w3.epoch(), 3);
    assert_eq!(
        w3.memtable_stats().await.unwrap().row_count,
        0,
        "boundary fallback must take max surviving epoch (2), not highest position epoch (1), skipping pos=4 orphan"
    );
    w3.close().await.unwrap();
}

#[tokio::test]
async fn test_orphan_only_shard_takeover_skips_orphans_without_advancing_replay_after() {
    let (store, base, _) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_orphan_empty";
    let schema = test_schema();
    let manifest_store = ShardManifestStore::new(Arc::clone(&store), &base, dir_id, shard_id, 0);

    // Case A: Writer 1 (epoch 1, K=4) fails at pos=1 while higher pipelined PUT
    // lands an unacked orphan at pos=2 (`replay_after = 0`).
    let (epoch1, _) = manifest_store.claim_epoch(0).await.unwrap();
    let wal_dir = shard_wal_path(&base, dir_id, &shard_id);
    let b_orphan = make_batch(&schema, 1, 6, 32);
    let d_orphan =
        serialize_pipelined_appender_batches(&[b_orphan], epoch1, Some(1), None).unwrap();
    store
        .put(&wal_dir.clone().join(wal_entry_filename(2)), &d_orphan)
        .await
        .unwrap();

    // Writer 2 (epoch 2) opens, bridges pos=1 & seals pos=3, replays 0 rows,
    // and closes WITHOUT any user writes.
    let w2 = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        ShardWriterConfig {
            shard_id,
            dir_id: dir_id.to_string(),
            durable_write: true,
            max_wal_flush_interval: Some(Duration::from_millis(20)),
            ..Default::default()
        },
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();
    assert_eq!(w2.epoch(), 2);
    assert_eq!(w2.memtable_stats().await.unwrap().row_count, 0);
    w2.close().await.unwrap();

    // `replay_after_wal_entry_position` must remain 0 because no SSTable was
    // flushed (strictly preserving SSTable coverage semantics per mem_wal.md).
    let m2 = manifest_store.refresh_latest().await.unwrap().unwrap();
    assert_eq!(
        m2.replay_after_wal_entry_position, 0,
        "orphan-only takeover without SSTable flush must not mutate replay_after"
    );
    assert!(m2.sstables.is_empty());
    assert!(m2.wal_entry_position_last_seen >= 3);

    // Case B: Prior writer bridged [pos1=e2 fence, pos2=e1 pipelined orphan,
    // pos3=e2 tail] and exited with `replay_after = 0`. Epoch 3 takeover skips
    // pos=2 during replay (0 rows) and preserves `replay_after == 0`.
    let shard_b = Uuid::new_v4();
    let manifest_b = ShardManifestStore::new(Arc::clone(&store), &base, dir_id, shard_b, 0);
    let (e1, _) = manifest_b.claim_epoch(0).await.unwrap();
    let (e2, _) = manifest_b.claim_epoch(0).await.unwrap();
    let wal_dir_b = shard_wal_path(&base, dir_id, &shard_b);
    let s2 = super::serialize_fence_sentinel(e2).unwrap();
    store
        .put(&wal_dir_b.clone().join(wal_entry_filename(1)), &s2)
        .await
        .unwrap();
    let b_orphan_b = make_batch(&schema, 10, 4, 32);
    let d_orphan_b =
        serialize_pipelined_appender_batches(&[b_orphan_b], e1, Some(1), None).unwrap();
    store
        .put(&wal_dir_b.clone().join(wal_entry_filename(2)), &d_orphan_b)
        .await
        .unwrap();
    store
        .put(&wal_dir_b.clone().join(wal_entry_filename(3)), &s2)
        .await
        .unwrap();

    let w3 = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        ShardWriterConfig {
            shard_id: shard_b,
            dir_id: dir_id.to_string(),
            durable_write: true,
            max_wal_flush_interval: Some(Duration::from_millis(20)),
            ..Default::default()
        },
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();
    assert_eq!(w3.epoch(), 3);
    assert_eq!(w3.memtable_stats().await.unwrap().row_count, 0);
    w3.close().await.unwrap();

    let m3 = manifest_b.refresh_latest().await.unwrap().unwrap();
    assert_eq!(
        m3.replay_after_wal_entry_position, 0,
        "takeover skipping orphans without SSTable flush must preserve replay_after == 0"
    );
    assert!(m3.sstables.is_empty());
}

#[tokio::test]
async fn test_rolling_upgrade_non_pipelined_entry_after_higher_epoch_sentinel_is_replayed() {
    let (store, base, _) = failing_memory_store().await;
    let dir_id = "dir_rolling_upgrade";
    let schema = test_schema();

    // Shard A: Reproduces rolling-upgrade mixed-version sequence where an old
    // K=1 `WalAppender` (epoch 1, canonical `writer_epoch`, lacking
    // post-discovery fence check) pauses before its first append, epoch 2
    // writes a fence sentinel at pos=1 and exits, and old epoch 1 resumes,
    // discovers pos=2, and writes an acknowledged entry at pos=2.
    // Epoch-3 replay MUST NOT drop that acknowledged non-pipelined entry.
    let shard_old = Uuid::new_v4();
    let manifest_old = ShardManifestStore::new(Arc::clone(&store), &base, dir_id, shard_old, 0);
    let (e1, _) = manifest_old.claim_epoch(0).await.unwrap();
    let (e2, _) = manifest_old.claim_epoch(0).await.unwrap();
    let wal_dir_old = shard_wal_path(&base, dir_id, &shard_old);
    let sentinel_e2 = super::serialize_fence_sentinel(e2).unwrap();
    store
        .put(
            &wal_dir_old.clone().join(wal_entry_filename(1)),
            &sentinel_e2,
        )
        .await
        .unwrap();
    // Construct a raw pre-upgrade Arrow IPC stream directly (simulating a
    // legacy serial writer that always overwrote `writer_epoch` with canonical
    // `e1.to_string()` while copying arbitrary caller metadata verbatim,
    // including the exact `v1:{e1}` and `mem_wal_pipelined=true` values).
    // Decoding must neither error nor misclassify the entry as pipelined, and
    // replay must preserve all acknowledged rows without dropping any metadata.
    let old_acked_batch = make_batch(&schema, 1, 5, 32);
    let mut legacy_meta = schema.metadata().clone();
    legacy_meta.insert(super::WRITER_EPOCH_KEY.to_string(), e1.to_string());
    legacy_meta.insert("mem_wal_pipelined".to_string(), "true".to_string());
    legacy_meta.insert(
        "lance:mem_wal:pipelined_put_epoch".to_string(),
        format!("v1:{e1}"),
    );
    legacy_meta.insert("custom_flag".to_string(), "false".to_string());
    let legacy_ipc_schema = Arc::new(Schema::new_with_metadata(
        schema.fields().to_vec(),
        legacy_meta,
    ));
    let mut old_acked_bytes = Vec::new();
    {
        let mut ipc_writer =
            arrow_ipc::writer::StreamWriter::try_new(&mut old_acked_bytes, &legacy_ipc_schema)
                .unwrap();
        ipc_writer.write(&old_acked_batch).unwrap();
        ipc_writer.finish().unwrap();
    }
    store
        .put(
            &wal_dir_old.clone().join(wal_entry_filename(2)),
            &old_acked_bytes,
        )
        .await
        .unwrap();

    let legacy_tailer = WalTailer::new(Arc::clone(&store), base.clone(), dir_id, shard_old);
    let legacy_decoded = legacy_tailer.read_entry(2).await.unwrap().unwrap();
    assert_eq!(legacy_decoded.writer_epoch, e1);
    assert!(
        !legacy_decoded.pipelined,
        "legacy canonical writer_epoch must never be misclassified as pipelined regardless of caller metadata"
    );
    assert_eq!(
        legacy_decoded.batches[0]
            .schema()
            .metadata()
            .get("lance:mem_wal:pipelined_put_epoch")
            .map(String::as_str),
        Some(format!("v1:{e1}").as_str()),
        "legacy caller metadata (including exact v1:{{epoch}}) must round-trip verbatim"
    );
    assert_eq!(
        legacy_decoded.batches[0]
            .schema()
            .metadata()
            .get("mem_wal_pipelined")
            .map(String::as_str),
        Some("true"),
    );

    let w3_old = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        ShardWriterConfig {
            shard_id: shard_old,
            dir_id: dir_id.to_string(),
            durable_write: true,
            max_wal_flush_interval: Some(Duration::from_millis(20)),
            ..Default::default()
        },
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();
    assert_eq!(w3_old.epoch(), 3);
    assert_eq!(
        w3_old.memtable_stats().await.unwrap().row_count,
        5,
        "rolling-upgrade non-pipelined entry at pos=2 must be replayed, not dropped"
    );
    w3_old.close().await.unwrap();

    // Shard B: Same positions and epochs, EXCEPT pos=2 carries the writer-owned
    // leading-zero `writer_epoch = "0{pe1}"` pipelined provenance (from a K>1
    // pipelined writer). Epoch-3 replay MUST skip that unacknowledged orphan.
    let shard_pipe = Uuid::new_v4();
    let manifest_pipe = ShardManifestStore::new(Arc::clone(&store), &base, dir_id, shard_pipe, 0);
    let (pe1, _) = manifest_pipe.claim_epoch(0).await.unwrap();
    let (pe2, _) = manifest_pipe.claim_epoch(0).await.unwrap();
    let wal_dir_pipe = shard_wal_path(&base, dir_id, &shard_pipe);
    let sentinel_pe2 = super::serialize_fence_sentinel(pe2).unwrap();
    store
        .put(
            &wal_dir_pipe.clone().join(wal_entry_filename(1)),
            &sentinel_pe2,
        )
        .await
        .unwrap();
    let orphan_batch = make_batch(&schema, 1, 5, 32);
    let orphan_bytes =
        serialize_pipelined_appender_batches(&[orphan_batch], pe1, Some(1), None).unwrap();
    store
        .put(
            &wal_dir_pipe.clone().join(wal_entry_filename(2)),
            &orphan_bytes,
        )
        .await
        .unwrap();

    let w3_pipe = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        ShardWriterConfig {
            shard_id: shard_pipe,
            dir_id: dir_id.to_string(),
            durable_write: true,
            max_wal_flush_interval: Some(Duration::from_millis(20)),
            ..Default::default()
        },
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();
    assert_eq!(w3_pipe.epoch(), 3);
    assert_eq!(
        w3_pipe.memtable_stats().await.unwrap().row_count,
        0,
        "pipelined lower-epoch orphan at pos=2 must be skipped"
    );
    w3_pipe.close().await.unwrap();
}

#[tokio::test]
async fn test_custom_gc_pruned_boundary_allows_non_pipelined_replay_and_fails_closed_on_pipelined()
{
    use lance_index::mem_wal::ShardManifest;

    let (store, base, _) = failing_memory_store().await;
    let dir_id = "dir_gc_pruned_anchor";
    let schema = test_schema();

    // Shard A: Custom GC deleted `<= replay_after (2)`, leaving a normal
    // non-pipelined entry at pos=3. Replay must succeed identically to K=1.
    let shard_k1 = Uuid::new_v4();
    let manifest_k1 = ShardManifestStore::new(Arc::clone(&store), &base, dir_id, shard_k1, 0);
    let (e1, _) = manifest_k1.claim_epoch(0).await.unwrap();
    manifest_k1
        .commit_update(e1, |current| ShardManifest {
            version: current.next_version(),
            replay_after_wal_entry_position: 2,
            wal_entry_position_last_seen: 2,
            ..current.clone()
        })
        .await
        .unwrap();
    let wal_dir_k1 = shard_wal_path(&base, dir_id, &shard_k1);
    let b3 = make_batch(&schema, 1, 4, 32);
    let d3 = serialize_appender_batches(&[b3], e1, Some(1), None).unwrap();
    store
        .put(&wal_dir_k1.clone().join(wal_entry_filename(3)), &d3)
        .await
        .unwrap();

    let w_k1 = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        ShardWriterConfig {
            shard_id: shard_k1,
            dir_id: dir_id.to_string(),
            durable_write: true,
            max_wal_flush_interval: Some(Duration::from_millis(20)),
            ..Default::default()
        },
        Arc::clone(&schema),
        vec![],
    )
    .await
    .unwrap();
    assert_eq!(w_k1.memtable_stats().await.unwrap().row_count, 4);
    w_k1.close().await.unwrap();

    // Shard B: Custom GC deleted `<= replay_after (2)`, leaving a `pipelined`
    // entry at pos=3. Without an epoch anchor <= 2, replay MUST fail closed.
    let shard_pipe = Uuid::new_v4();
    let manifest_pipe = ShardManifestStore::new(Arc::clone(&store), &base, dir_id, shard_pipe, 0);
    let (pe1, _) = manifest_pipe.claim_epoch(0).await.unwrap();
    manifest_pipe
        .commit_update(pe1, |current| ShardManifest {
            version: current.next_version(),
            replay_after_wal_entry_position: 2,
            wal_entry_position_last_seen: 2,
            ..current.clone()
        })
        .await
        .unwrap();
    let wal_dir_pipe = shard_wal_path(&base, dir_id, &shard_pipe);
    let pb3 = make_batch(&schema, 1, 4, 32);
    let pd3 = serialize_pipelined_appender_batches(&[pb3], pe1, Some(1), None).unwrap();
    store
        .put(&wal_dir_pipe.clone().join(wal_entry_filename(3)), &pd3)
        .await
        .unwrap();

    let err = ShardWriter::open(
        Arc::clone(&store),
        base.clone(),
        "memory:///",
        ShardWriterConfig {
            shard_id: shard_pipe,
            dir_id: dir_id.to_string(),
            durable_write: true,
            max_wal_flush_interval: Some(Duration::from_millis(20)),
            ..Default::default()
        },
        Arc::clone(&schema),
        vec![],
    )
    .await
    .err()
    .expect("missing epoch anchor with pipelined entry at pos=3 must fail closed");
    assert!(
        err.to_string()
            .contains("earlier epoch anchors were removed"),
        "expected missing anchor error, got: {err}"
    );
}

#[tokio::test]
async fn test_non_pipelined_replay_does_not_read_boundary_entry() {
    use lance_index::mem_wal::ShardManifest;

    let (store, base, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let dir_id = "dir_lazy_boundary";
    let schema = test_schema();
    let manifest_store = ShardManifestStore::new(Arc::clone(&store), &base, dir_id, shard_id, 0);
    let (e1, _) = manifest_store.claim_epoch(0).await.unwrap();

    let wal_dir = shard_wal_path(&base, dir_id, &shard_id);
    // Write a boundary entry at pos=2 (`replay_after = 2`) and a non-pipelined
    // unflushed entry at pos=3 (`K = 1`).
    let b2 = make_batch(&schema, 1, 2, 32);
    let d2 = serialize_appender_batches(&[b2], e1, Some(1), None).unwrap();
    let boundary_path = wal_dir.clone().join(wal_entry_filename(2));
    store.put(&boundary_path, &d2).await.unwrap();

    let b3 = make_batch(&schema, 10, 4, 32);
    let d3 = serialize_appender_batches(&[b3], e1, Some(2), None).unwrap();
    store
        .put(&wal_dir.clone().join(wal_entry_filename(3)), &d3)
        .await
        .unwrap();

    manifest_store
        .commit_update(e1, |current| ShardManifest {
            version: current.next_version(),
            replay_after_wal_entry_position: 2,
            wal_entry_position_last_seen: 2,
            // Generation 1 flushed through the boundary; pos=3 opens generation 2.
            current_generation: 2,
            ..current.clone()
        })
        .await
        .unwrap();

    // Arm a blocking GET hook on the boundary entry (pos=2). If replay attempts
    // to download/parse `boundary_pos` when replaying non-pipelined entries,
    // `ShardWriter::open` will stall and time out.
    let (mut boundary_get_started, _resume_boundary_get) =
        controls.hold_next_full_get(boundary_path);

    let w2 = tokio::time::timeout(
        Duration::from_secs(5),
        ShardWriter::open(
            Arc::clone(&store),
            base.clone(),
            "memory:///",
            ShardWriterConfig {
                shard_id,
                dir_id: dir_id.to_string(),
                durable_write: true,
                max_wal_flush_interval: Some(Duration::from_millis(20)),
                ..Default::default()
            },
            Arc::clone(&schema),
            vec![],
        ),
    )
    .await
    .expect("non-pipelined replay must not read boundary_pos=2")
    .unwrap();
    assert_eq!(w2.memtable_stats().await.unwrap().row_count, 4);
    assert!(
        boundary_get_started.try_recv().is_err(),
        "boundary_pos=2 must not receive any GET during non-pipelined replay"
    );
    w2.close().await.unwrap();
}

/// A WAL entry that can't be durable by its Blob v2 upload deadline is never
/// acknowledged: no attempt starts past the deadline, and one in flight times
/// out at it. The writer poisons, since cleanup may collect the payloads. The
/// test clock reads the Unix epoch, so a deadline of 0 has passed.
#[tokio::test]
async fn test_put_past_blob_upload_deadline_poisons_without_writing() {
    for (deadline, hang) in [(0, false), (200, true)] {
        let (store, base, controls) = failing_memory_store().await;
        let shard_id = Uuid::new_v4();
        let dir_id = "dir_blob_deadline";
        let manifests = Arc::new(ShardManifestStore::new(
            Arc::clone(&store),
            &base,
            dir_id,
            shard_id,
            2,
        ));
        let (epoch, _) = manifests.claim_epoch(1).await.unwrap();
        let appender = WalAppender::with_claimed_epoch(
            Arc::clone(&store),
            base.clone(),
            dir_id,
            shard_id,
            manifests,
            epoch,
            1,
            WalRetryConfig::default(),
        );
        let batch = make_batch(&test_schema(), 0, 8, 64);
        let data = bytes::Bytes::from(
            serialize_pipelined_appender_batches(&[batch], epoch, Some(1), None).unwrap(),
        );
        let entry = shard_wal_path(&base, dir_id, &shard_id).join(wal_entry_filename(1));
        // Never released: the PUT hangs until the deadline drops it.
        let _held = hang.then(|| controls.hold_next_put(entry.clone()));

        let error = appender
            .put_encoded_at_position(1, data, 1, 8, false, Some(deadline))
            .await
            .unwrap_err();
        assert_eq!(
            error.fence_reason(),
            Some(lance_core::FenceReason::PersistenceFailure)
        );
        assert!(error.to_string().contains("upload deadline"), "{error}");
        assert!(!store.exists(&entry).await.unwrap());
    }
}
