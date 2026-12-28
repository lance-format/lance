// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shard writer close-stage composition.

use super::super::*;
use crate::dataset::mem_wal::test_util::failing_memory_store;
use crate::dataset::mem_wal::wal::WalTailer;
use crate::dataset::mem_wal::write::tasks::MessageHandler;
use crate::dataset::mem_wal::write::test_support::{
    create_local_store, create_test_batch, create_test_schema, memtable_config_with_pk,
};
use arrow_array::types::Int32Type;

#[test]
fn test_merge_close_stage_preserves_first_error() {
    let result = ShardWriter::merge_close_stage(
        Err(Error::io("primary close error")),
        "secondary close stage",
        Err(Error::io("secondary close error")),
    );

    let error = result.expect_err("close must preserve the first error");
    assert!(matches!(&error, Error::IO { .. }));
    assert!(
        error.to_string().contains("primary close error"),
        "unexpected error: {error}"
    );
    assert!(
        !error.to_string().contains("secondary close error"),
        "secondary error replaced the primary error: {error}"
    );
}

/// Puts crossing the WAL size threshold while a trigger is queued add no
/// second one: the queued trigger appends everything pending once taken.
#[tokio::test]
async fn test_write_path_queues_at_most_one_wal_trigger() {
    let (store, base_path, base_uri, _temp) = create_local_store().await;
    let schema = create_test_schema();
    let mut writer = ShardWriter::open(
        store,
        base_path,
        base_uri,
        ShardWriterConfig {
            shard_id: Uuid::new_v4(),
            max_wal_buffer_size: 1,
            max_wal_flush_interval: Some(Duration::from_secs(60)),
            ..Default::default()
        },
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();
    writer.task_executor.shutdown_all().await.unwrap();
    let WriterMode::MemTable { writer_state, .. } = &mut writer.mode else {
        unreachable!("the test enables memtables");
    };
    let writer_state = Arc::get_mut(writer_state).unwrap();
    let (wal_tx, mut wal_rx) = mpsc::unbounded_channel();
    let (index_tx, _index_rx) = mpsc::unbounded_channel();
    writer_state.wal_flush_tx = wal_tx;
    writer_state.index_apply_tx = index_tx;

    for start in 0..3 {
        writer
            .put_no_wait(vec![create_test_batch(&schema, start * 10, 10)])
            .await
            .unwrap();
    }
    assert!(wal_rx.try_recv().is_ok());
    assert!(wal_rx.try_recv().is_err());

    // The handler releases the claim as it takes the trigger.
    writer.wal_flusher.release_pending_trigger();
    writer
        .put_no_wait(vec![create_test_batch(&schema, 30, 10)])
        .await
        .unwrap();
    assert!(wal_rx.try_recv().is_ok());
    assert!(wal_rx.try_recv().is_err());
}

/// The one queued write-path trigger appends through the active memtable, so
/// a newer generation's size crossing coalesced behind a trigger for a frozen
/// generation does not wait for another put or a close.
#[tokio::test]
async fn test_coalesced_wal_trigger_appends_through_the_active_memtable() {
    let (store, base_path, base_uri, _temp) = create_local_store().await;
    let schema = create_test_schema();
    let mut writer = ShardWriter::open(
        store,
        base_path,
        base_uri,
        ShardWriterConfig {
            shard_id: Uuid::new_v4(),
            durable_write: false,
            max_wal_buffer_size: 1,
            max_wal_flush_interval: None,
            ..Default::default()
        },
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();
    writer.task_executor.shutdown_all().await.unwrap();
    let WriterMode::MemTable {
        state,
        writer_state,
        ..
    } = &mut writer.mode
    else {
        unreachable!("the test enables memtables");
    };
    let state = Arc::clone(state);
    let writer_state = Arc::get_mut(writer_state).unwrap();
    let (wal_tx, mut wal_rx) = mpsc::unbounded_channel();
    let (index_tx, _index_rx) = mpsc::unbounded_channel();
    writer_state.wal_flush_tx = wal_tx;
    writer_state.index_apply_tx = index_tx;
    let (epoch, max_rows, max_batches) = (
        writer_state.epoch,
        writer_state.max_memtable_rows,
        writer_state.max_memtable_batches,
    );

    writer
        .put_no_wait(vec![create_test_batch(&schema, 0, 10)])
        .await
        .unwrap();
    // Freeze the first generation without dispatching its own flushes, so the
    // queued trigger is the only thing left to append either generation.
    {
        let mut guard = state.write().await;
        let next = guard
            .schema
            .new_memtable(
                guard.memtable.generation() + 1,
                guard.memtable.batch_store().global_end(),
                None,
                epoch,
                max_rows,
                max_batches,
                writer.wal_flusher.cursors(),
            )
            .unwrap();
        let mut frozen = std::mem::replace(&mut guard.memtable, next);
        guard.wal_flush_trigger_count = 0;
        frozen.freeze(guard.last_flushed_wal_entry_position);
        guard.frozen_memtables.push_back(FrozenMemTable {
            memtable: Arc::new(frozen),
            flushed_at_ms: None,
        });
    }
    writer
        .put_no_wait(vec![create_test_batch(&schema, 10, 10)])
        .await
        .unwrap();
    let trigger = wal_rx.try_recv().unwrap();
    assert!(wal_rx.try_recv().is_err());

    let mut handler = WalFlushHandler::new(
        Arc::clone(&writer.wal_flusher),
        Some(Arc::clone(&state)),
        None,
        None,
        new_shared_stats(),
        None,
    );
    handler.handle(trigger).await.unwrap();
    let active_end = state.read().await.memtable.batch_store().global_end();
    assert_eq!(active_end, 2);
    // The active store's PUT can still be in flight when the trigger returns.
    tokio::time::timeout(Duration::from_secs(5), async {
        while writer.wal_flusher.durable() < active_end {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the trigger must append both generations");
    assert_eq!(writer.wal_flusher.durable(), active_end);
}

/// Ids of the batches in the WAL entries that have landed, in position order.
async fn landed_ids(tailer: &WalTailer) -> Vec<i32> {
    let mut ids = Vec::new();
    let mut position = 1;
    while let Some(entry) = tailer.read_entry(position).await.unwrap() {
        for batch in &entry.batches {
            ids.extend(batch.column(0).as_primitive::<Int32Type>().values());
        }
        position += 1;
    }
    ids
}

/// Concurrent durable writers whose appends encode behind the PUT in flight:
/// a put is acknowledged only once the entry holding it has landed, and the
/// WAL holds every batch exactly once, in batch order.
#[tokio::test]
async fn test_pipelined_wal_appends_under_concurrent_writers() {
    let (store, base_path, controls) = failing_memory_store().await;
    let schema = create_test_schema();
    let shard_id = Uuid::new_v4();
    let writer = Arc::new(
        ShardWriter::open(
            store.clone(),
            base_path.clone(),
            "memory:///",
            memtable_config_with_pk(shard_id),
            schema.clone(),
            vec![],
        )
        .await
        .unwrap(),
    );
    let tailer = Arc::new(WalTailer::new(store, base_path, "", shard_id));
    // Hold one PUT so the puts behind it encode while it is in flight.
    let (entered, release) = controls.hold_next_put(writer.wal_flusher.wal_entry_path(2));
    let writers: Vec<_> = (0..4)
        .map(|writer_id| {
            let (writer, tailer, schema) = (writer.clone(), tailer.clone(), schema.clone());
            tokio::spawn(async move {
                for put in 0..8 {
                    let id = writer_id * 100 + put;
                    writer
                        .put(vec![create_test_batch(&schema, id, 1)])
                        .await
                        .unwrap();
                    assert!(
                        landed_ids(&tailer).await.contains(&id),
                        "put {id} was acknowledged before its WAL entry landed"
                    );
                }
            })
        })
        .collect();
    tokio::time::timeout(Duration::from_secs(5), entered)
        .await
        .unwrap()
        .unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    release.send(()).unwrap();
    for task in writers {
        tokio::time::timeout(Duration::from_secs(30), task)
            .await
            .unwrap()
            .unwrap();
    }

    let WriterMode::MemTable { state, .. } = &writer.mode else {
        unreachable!("the test enables memtables");
    };
    let batch_store = state.read().await.memtable.batch_store();
    let batch_order: Vec<i32> = (0..batch_store.len())
        .map(|position| {
            batch_store
                .get(position)
                .unwrap()
                .data
                .column(0)
                .as_primitive::<Int32Type>()
                .value(0)
        })
        .collect();
    assert_eq!(batch_order.len(), 32);
    assert_eq!(landed_ids(&tailer).await, batch_order);
    Arc::into_inner(writer).unwrap().close().await.unwrap();
}
