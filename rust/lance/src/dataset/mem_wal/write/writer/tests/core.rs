// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shard writer close-stage composition.

use super::super::*;
use crate::dataset::mem_wal::write::test_support::{
    create_local_store, create_test_batch, create_test_schema,
};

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
