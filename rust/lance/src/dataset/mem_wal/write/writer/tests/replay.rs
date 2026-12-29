// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Open-time replay, generation recovery, and writer poisoning.

use super::super::*;
use super::support::*;
use crate::Dataset;
use crate::dataset::mem_wal::observer::WalObserver;
use crate::dataset::mem_wal::scanner::{LsmScanner, ShardSnapshot};
use crate::dataset::mem_wal::test_util::{failing_memory_store, observable_store_params};
use crate::dataset::mem_wal::util::{
    manifest_filename, shard_manifest_path, shard_wal_path, wal_entry_filename,
};
use crate::dataset::mem_wal::wal::{
    serialize_appender_batches, serialize_pipelined_appender_batches,
};
use crate::dataset::mem_wal::write::test_support::*;
use crate::index::DatasetIndexExt;
use arrow_array::cast::AsArray;
use arrow_array::types::Int8Type;
use arrow_array::{
    DictionaryArray, FixedSizeListArray, Float32Array, Int8Array, Int32Array, ListArray,
    RecordBatchIterator, StringArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field};
use lance_core::FenceReason;
use lance_io::storage::StorageRegistry;
use rstest::rstest;

/// A dictionary can hold more entries than its keys address, and arrow panics when it
/// rebuilds a list of one, which the filter of an in-memory read does.  A WAL-only writer
/// logs the caller's batch as it is, so its entry stands for one logged before `put`
/// dropped such entries.
#[rstest]
#[tokio::test]
async fn test_put_and_replay_take_a_dictionary_with_more_entries_than_its_keys_address(
    #[values(false, true)] replayed: bool,
) {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let shard_id = Uuid::new_v4();
    let tags = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![Some(0), None, Some(127)]),
        Arc::new(StringArray::from_iter_values(
            (0..130).map(|i| format!("tag-{i}")),
        )),
    )
    .unwrap();
    let item = Arc::new(Field::new("item", tags.data_type().clone(), true));
    let tags = ListArray::new(
        item,
        OffsetBuffer::from_lengths([1, 1, 1]),
        Arc::new(tags),
        None,
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        create_pk_test_schema().field(0).clone(),
        Field::new("tags", tags.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0, 1, 2])), Arc::new(tags)],
    )
    .unwrap();
    let open = async |enable_memtable| {
        let config = ShardWriterConfig {
            enable_memtable,
            ..memtable_config_with_pk(shard_id)
        };
        let (store, path, uri) = (store.clone(), base_path.clone(), base_uri.clone());
        ShardWriter::open(store, path, uri, config, schema.clone(), vec![])
            .await
            .unwrap()
    };

    if replayed {
        let writer = open(false).await;
        writer.put(vec![batch.clone()]).await.unwrap();
        writer.close().await.unwrap();
    }
    let writer = open(true).await;
    if !replayed {
        writer.put(vec![batch]).await.unwrap();
    }

    let read = writer
        .scan()
        .await
        .unwrap()
        .filter("id >= 1")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let tags = arrow_cast::cast(read["tags"].as_list::<i32>().values(), &DataType::Utf8).unwrap();
    let tags = tags.as_string::<i32>().iter().collect::<Vec<_>>();
    assert_eq!(tags, [None, Some("tag-127")]);
}

/// Capacity survives WAL replay; rejection is atomic and leaves indices and
/// deletions in the same row coordinates as the single-fragment flush.
#[tokio::test]
async fn test_dictionary_capacity_survives_replay_and_flush() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let shard_id = Uuid::new_v4();
    let schema = Arc::new(ArrowSchema::new(vec![
        create_pk_test_schema().field(0).clone(),
        Field::new(
            "name",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            true,
        ),
    ]));
    let config = ShardWriterConfig {
        durable_write: true,
        max_wal_buffer_size: 1,
        max_wal_flush_interval: Some(Duration::from_secs(60)),
        ..memtable_config_with_pk(shard_id)
    };
    let index_specs = vec![MemIndexSpec::btree("id_btree", 0, "id")];
    let batch = |start, count| {
        let names = DictionaryArray::<Int8Type>::try_new(
            (0..count).map(|i| i as i8).collect::<Int8Array>(),
            Arc::new(StringArray::from_iter_values(
                (start..start + count).map(|i| format!("v{i}")),
            )),
        )
        .unwrap();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(start..start + count)),
                Arc::new(names),
            ],
        )
        .unwrap()
    };
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        config.clone(),
        schema.clone(),
        index_specs.clone(),
    )
    .await
    .unwrap();

    // Even an empty generation must reject an atomic write that cannot fit.
    let error = writer
        .put(vec![batch(0, 100), batch(100, 100)])
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("capacity of 128"));
    assert_eq!(writer.memtable_stats().await.unwrap().row_count, 0);
    let (_, watcher) = writer.put_no_wait(vec![batch(0, 100)]).await.unwrap();
    let mut watcher = watcher.unwrap();
    watcher.wait().await.unwrap();
    drop(writer);
    watcher
        .wait()
        .await
        .expect("a completed write must stay observable after dropping the writer");

    // Reopening rebuilds the budget from the accepted WAL batches.
    let writer = ShardWriter::open(
        store,
        base_path,
        base_uri.clone(),
        config,
        schema.clone(),
        index_specs,
    )
    .await
    .unwrap();
    // The first batch would fit exactly; the second makes the entire put fail.
    let error = writer
        .put_no_wait(vec![batch(100, 28), batch(128, 1)])
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("129 distinct encoded values"));
    assert_eq!(writer.memtable_stats().await.unwrap().row_count, 100);
    assert_eq!(writer.memtable_stats().await.unwrap().batch_count, 1);
    let absent = writer
        .scan()
        .await
        .unwrap()
        .filter("id = 100")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        absent.num_rows(),
        0,
        "a rejected prefix must not reach the index"
    );

    // Overlap fills the budget to exactly 128 distinct values. Repeated values,
    // null keys, null dictionary values and all-null tombstones still fit.
    writer.put(vec![batch(28, 100)]).await.unwrap();
    let names = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![Some(0), None, Some(1)]),
        Arc::new(StringArray::from(vec![Some("v127"), None])),
    )
    .unwrap();
    let updates = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0, 1, 2])), Arc::new(names)],
    )
    .unwrap();
    writer.put(vec![updates]).await.unwrap();
    writer.delete(vec![id_only_keys(&[3])]).await.unwrap();
    let error = writer.put(vec![batch(128, 1)]).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("129 distinct encoded values"));
    writer
        .force_freeze_active()
        .await
        .unwrap()
        .wait()
        .await
        .unwrap();

    let manifest = writer.manifest().await.unwrap().unwrap();
    assert_eq!(manifest.sstables.len(), 1);
    let first = &manifest.sstables[0];
    let uri = format!("{base_uri}/_mem_wal/{shard_id}/{}", first.path);
    let generation = Dataset::open(&uri).await.unwrap();
    assert_eq!(generation.get_fragments().len(), 1);
    assert_eq!(generation.load_indices().await.unwrap()[0].name, "id_btree");
    let mut scan = generation.scan();
    scan.filter("id = 0").unwrap().with_row_address();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    let updated = scan.try_into_batch().await.unwrap();
    assert_eq!(updated.num_rows(), 1, "the old PK row must be deleted");
    assert_eq!(
        updated["_rowaddr"]
            .as_primitive::<arrow_array::types::UInt64Type>()
            .value(0),
        200
    );
    let names = arrow_cast::cast(&updated["name"], &DataType::Utf8).unwrap();
    assert_eq!(names.as_string::<i32>().value(0), "v127");
    let nulls = generation
        .scan()
        .filter("id IN (1, 2)")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(nulls.num_rows(), 2);
    assert_eq!(nulls["name"].logical_null_count(), 2);

    // The documented retry goes into a fresh generation with independent capacity.
    writer.put(vec![batch(100, 100)]).await.unwrap();
    writer
        .force_freeze_active()
        .await
        .unwrap()
        .wait()
        .await
        .unwrap();
    let manifest = writer.manifest().await.unwrap().unwrap();
    assert_eq!(manifest.sstables.len(), 2);
    let second = manifest
        .sstables
        .iter()
        .find(|s| s.generation != first.generation)
        .unwrap();
    let uri = format!("{base_uri}/_mem_wal/{shard_id}/{}", second.path);
    let generation = Dataset::open(&uri).await.unwrap();
    assert_eq!(generation.get_fragments().len(), 1);
    assert_eq!(generation.count_rows(None).await.unwrap(), 100);

    // Read across both flushed fragments. Projecting the PK avoids asking
    // Arrow to concatenate more than 128 values into one Int8 dictionary.
    let base = Dataset::write(
        RecordBatchIterator::new([Ok(batch(0, 1))], schema.clone()),
        &base_uri,
        None,
    )
    .await
    .unwrap();
    let mut snapshot =
        ShardSnapshot::new(shard_id).with_current_generation(manifest.current_generation);
    for sstable in &manifest.sstables {
        snapshot = snapshot.with_sstable(sstable.generation, sstable.path.clone());
    }
    let scanned = LsmScanner::new(Arc::new(base), vec![snapshot], vec!["id".to_string()])
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = scanned["id"]
        .as_primitive::<arrow_array::types::Int32Type>()
        .values()
        .to_vec();
    ids.sort_unstable();
    assert_eq!(ids, (0..200).filter(|id| *id != 3).collect::<Vec<_>>());
    writer.close().await.unwrap();
}

#[tokio::test]
async fn test_writer_poisons_on_persistence_failure_and_recovers_on_reopen() {
    let (store, base_path, controls) = failing_memory_store().await;
    let base_uri = "memory:///";
    let shard_id = Uuid::new_v4();
    let schema = schema_with_pk();
    controls.fail_wal_puts(usize::MAX);

    let config = ShardWriterConfig {
        max_wal_persist_retries: 1,
        wal_persist_retry_base_delay: Duration::from_millis(1),
        ..memtable_config_with_pk(shard_id)
    };

    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri,
        config.clone(),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();

    // The durable put waits on the flush, which poisons after its retries.
    let err = writer
        .put(vec![create_test_batch(&schema, 0, 1)])
        .await
        .unwrap_err();
    assert_eq!(err.fence_reason(), Some(FenceReason::PersistenceFailure));

    // A poisoned writer rejects further writes fast, same typed reason.
    let err = writer
        .put(vec![create_test_batch(&schema, 1, 1)])
        .await
        .unwrap_err();
    assert_eq!(err.fence_reason(), Some(FenceReason::PersistenceFailure));

    // ...and rejects *reads* too. Batch 0 was committed to the BatchStore
    // before its WAL PUT failed, so a poisoned writer that still served
    // reads would hand out a row that is not durable and that replay will
    // not reproduce — a divergent snapshot. Mirrors SlateDB's
    // `check_closed()` at the top of every read.
    for reason in [
        writer.scan().await.err().and_then(|e| e.fence_reason()),
        writer
            .active_memtable_ref()
            .await
            .err()
            .and_then(|e| e.fence_reason()),
        writer
            .in_memory_memtable_refs()
            .await
            .err()
            .and_then(|e| e.fence_reason()),
    ] {
        assert_eq!(reason, Some(FenceReason::PersistenceFailure));
    }

    // Stats stay readable: this is what an operator (and the eviction path)
    // inspects to decide what to do about the poisoned shard.
    writer.memtable_stats().await.unwrap();
    drop(writer);

    // Storage heals: reopening replays the WAL and accepts writes again.
    controls.recover();
    let writer = ShardWriter::open(store, base_path, base_uri, config, schema.clone(), vec![])
        .await
        .unwrap();
    writer
        .put(vec![create_test_batch(&schema, 2, 1)])
        .await
        .unwrap();
}

/// A doomed open must fail on local validation *before* it claims the epoch,
/// so it cannot fence the healthy writer already serving the shard. The
/// index-config check used to run *after* `claim_epoch` (and, for a successor,
/// after `write_fence_sentinel`), so a rejected open still bumped the stored
/// epoch and fenced the incumbent.
#[tokio::test]
async fn test_doomed_open_does_not_fence_incumbent() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();

    let writer_a = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        memtable_config_with_pk(shard_id),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();
    writer_a
        .put(vec![create_test_batch(&schema, 0, 1)])
        .await
        .unwrap();

    // An index spec that disagrees with the schema (FTS on the Int32 `id`
    // column) is rejected on local validation. On the old path this rejection
    // landed only after the epoch had already been claimed.
    let bad_fts = MemIndexSpec::fts("bad_fts", 0, "id");
    let err = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        memtable_config_with_pk(shard_id),
        schema.clone(),
        vec![bad_fts],
    )
    .await
    .map(|_| ())
    .expect_err("an FTS index on a non-Utf8 column must be rejected");
    assert!(
        err.to_string().contains("bad_fts") && err.to_string().contains("Utf8"),
        "unexpected error: {err}"
    );

    // A zero-capacity batch store used to panic after fencing the incumbent.
    let err = ShardWriter::open(
        store,
        base_path,
        base_uri,
        memtable_config_with_pk(shard_id).with_max_memtable_batches(0),
        schema.clone(),
        vec![],
    )
    .await
    .err()
    .expect("a zero batch capacity must be rejected before claiming the shard");
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(err.to_string().contains("max_memtable_batches"), "{err}");

    // The incumbent is untouched: not fenced, still accepting writes.
    writer_a.check_fenced().await.unwrap();
    writer_a
        .put(vec![create_test_batch(&schema, 1, 1)])
        .await
        .unwrap();
    writer_a.close().await.unwrap();
}

/// A failed dispatch during `freeze_memtable` must not drop the outgoing
/// table's rows from the read view. The active memtable is replaced before
/// the WAL-flush and index-apply sends; a send that failed (background tasks
/// gone) used to return before the outgoing table was retained in
/// `frozen_memtables`, so its accepted rows silently vanished — a scan
/// returned 0 rows with no error. The writer must instead retain the table
/// and poison, so reads fail fast rather than serve a divergent snapshot.
#[tokio::test]
async fn test_freeze_dispatch_failure_retains_rows_and_poisons() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();

    // Non-durable + a ticker that does not fire during the test: the put is
    // read-your-writes (waits for its index apply) but nothing is WAL-flushed,
    // so the freeze below still owes a WAL append.
    let config = ShardWriterConfig {
        durable_write: false,
        max_wal_flush_interval: Some(crate::dataset::mem_wal::MAX_WAL_FLUSH_INTERVAL),
        ..memtable_config_with_pk(shard_id)
    };
    let writer = ShardWriter::open(store, base_path, base_uri, config, schema.clone(), vec![])
        .await
        .unwrap();

    writer
        .put(vec![create_test_batch(&schema, 0, 10)])
        .await
        .unwrap();
    assert_eq!(writer.memtable_stats().await.unwrap().row_count, 10);

    // Tear the background tasks down without using `abort`, which poisons
    // the writer before shutdown. This test specifically exercises the
    // freeze dispatch failure as the first terminal error.
    writer.task_executor.shutdown_all().await.unwrap();

    let err = writer
        .force_freeze_active()
        .await
        .expect_err("force_freeze_active must surface the failed dispatch");
    assert!(
        err.to_string().contains("channel closed"),
        "unexpected error: {err}"
    );

    // The failure poisoned the writer: reads fail fast instead of returning a
    // silent zero-row snapshot of a shard whose rows were dropped.
    assert!(
        writer.scan().await.is_err(),
        "a poisoned writer must reject reads, not serve a divergent snapshot"
    );
    assert!(writer.in_memory_memtable_refs().await.is_err());
}

/// A WAL holding more batches than one memtable's capacity must reopen.
///
/// WAL-only entries name no generation, so only this size rule splits them.
#[tokio::test]
async fn test_replay_rotates_when_wal_exceeds_one_memtable() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();

    const N: i32 = 8;

    // Writer A is WAL-only, so its eight entries name no generation.
    let writer_a_config = ShardWriterConfig {
        enable_memtable: false,
        ..memtable_config_with_pk(shard_id)
    };
    // Writer B has a *two-batch* capacity, so replaying that eight-entry WAL is
    // exactly what must rotate. Keeping the configs distinct isolates replay
    // rotation from the live rotation writer A would otherwise do concurrently.
    let config = ShardWriterConfig {
        max_memtable_batches: 2,
        ..memtable_config_with_pk(shard_id)
    };

    {
        let writer_a = ShardWriter::open(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            writer_a_config,
            schema.clone(),
            vec![],
        )
        .await
        .unwrap();
        for id in 0..N {
            writer_a
                .put(vec![create_test_batch(&schema, id, 1)])
                .await
                .unwrap();
        }
        // Drop without close: only the WAL survives, and it holds more batches
        // than writer B's memtable can.
    }

    // Total rows across the active memtable plus every SSTable.
    // Distinct ids, so no cross-generation dedup — a plain sum is exact.
    async fn total_rows(writer: &ShardWriter, base_uri: &str, shard_id: Uuid) -> usize {
        let mut rows = writer.memtable_stats().await.unwrap().row_count;
        let manifest = writer.manifest().await.unwrap().unwrap();
        for sstable in &manifest.sstables {
            let gen_uri = format!("{}/_mem_wal/{}/{}", base_uri, shard_id, sstable.path);
            let dataset = crate::Dataset::open(&gen_uri).await.unwrap();
            rows += dataset.count_rows(None).await.unwrap();
        }
        rows
    }

    // Reopen. This used to fail with a full-batch-store error.
    let writer_b = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        config.clone(),
        schema.clone(),
        vec![],
    )
    .await
    .expect("a WAL larger than one memtable must still reopen");

    // Rotation produced frozen memtables, and replay flushed each to a Lance
    // generation rather than holding it in memory or leaving it in the WAL.
    let manifest = writer_b.manifest().await.unwrap().unwrap();
    assert!(
        !manifest.sstables.is_empty(),
        "replay must have frozen and flushed at least one full memtable"
    );

    // Every row survived, split between the SSTables and the
    // active (partial) memtable.
    assert_eq!(
        total_rows(&writer_b, &base_uri, shard_id).await as i32,
        N,
        "every replayed row must be durable, across generations and the active memtable"
    );
    writer_b.close().await.unwrap();

    // Because the frozen memtables were flushed, the manifest's replay cursor
    // advanced past their WAL entries — so a second reopen replays only the
    // tail and still accounts for every row. The WAL truncates across reopens
    // rather than growing without bound.
    let writer_c = ShardWriter::open(store, base_path, base_uri.clone(), config, schema, vec![])
        .await
        .unwrap();
    assert_eq!(total_rows(&writer_c, &base_uri, shard_id).await as i32, N);
    writer_c.close().await.unwrap();
}

/// The same rotation, driven by `max_memtable_rows` instead of the batch cap.
///
/// Replay sizes each memtable's HNSW graph to that cap, so a WAL holding more
/// rows than one memtable's capacity has to rotate for `open()` to succeed.
#[tokio::test]
async fn test_replay_rotates_when_wal_exceeds_the_row_cap() {
    use lance_arrow::FixedSizeListArrayExt;

    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let dim = 8;
    let schema = hnsw_schema(dim);
    let shard_id = Uuid::new_v4();
    let cap = 8;

    let vector_batch = |start: i32, rows: usize| {
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from(
                (0..rows * dim as usize)
                    .map(|v| v as f32 * 0.01)
                    .collect::<Vec<_>>(),
            ),
            dim,
        )
        .unwrap();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(
                    (start..start + rows as i32).collect::<Vec<_>>(),
                )),
                Arc::new(vectors),
            ],
        )
        .unwrap()
    };

    // Writer A is WAL-only, so its entries name no generation.
    let writer_a_config = ShardWriterConfig {
        enable_memtable: false,
        ..memtable_config_with_pk(shard_id)
    };
    // Writer B caps a memtable at 8 rows — and sizes its HNSW graph to match.
    let config = ShardWriterConfig {
        max_memtable_rows: cap,
        ..memtable_config_with_pk(shard_id)
    };

    {
        let writer_a = ShardWriter::open(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            writer_a_config,
            schema.clone(),
            // WAL-only mode builds no index; writer B carries the HNSW specs.
            vec![],
        )
        .await
        .unwrap();
        for round in 0..8i32 {
            writer_a
                .put(vec![vector_batch(round * 4, 4)])
                .await
                .unwrap();
        }
    }

    // Replay has 32 rows to place into memtables capped at 8.
    let writer_b = ShardWriter::open(store, base_path, base_uri, config, schema, hnsw_specs())
        .await
        .expect("a WAL holding more rows than the cap must still reopen");

    let manifest = writer_b.manifest().await.unwrap().unwrap();
    assert!(
        !manifest.sstables.is_empty(),
        "replay must have frozen and flushed the memtables it filled"
    );
    let stats = writer_b.memtable_stats().await.unwrap();
    assert!(
        stats.row_count <= cap,
        "replay left {} rows in a memtable capped at {cap}",
        stats.row_count
    );

    writer_b.close().await.unwrap();
}

#[rstest]
#[case::unchanged(None, None, None)]
#[case::rows(Some(4), None, None)]
#[case::batches(None, Some(1), None)]
#[case::bytes(None, None, Some(1))]
#[tokio::test]
async fn test_replay_lower_limits_preserve_wal_only_rows_and_later_writes(
    #[case] max_rows: Option<usize>,
    #[case] max_batches: Option<usize>,
    #[case] max_bytes: Option<usize>,
    #[values(1, 2)] max_in_flight_wal_puts: usize,
) {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();
    let config = ShardWriterConfig {
        max_in_flight_wal_puts,
        ..memtable_config_with_pk(shard_id)
    };
    let open = |config| {
        ShardWriter::open(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            config,
            schema.clone(),
            vec![],
        )
    };

    let writer = open(ShardWriterConfig {
        enable_memtable: false,
        ..config.clone()
    })
    .await
    .unwrap();
    writer
        .put(vec![create_test_batch(&schema, 0, 4)])
        .await
        .unwrap();
    writer
        .put(vec![create_test_batch(&schema, 4, 4)])
        .await
        .unwrap();
    writer.close().await.unwrap();

    // The recovered WAL-only rows and this acknowledged write must survive
    // even if the next open cannot fit the original generation.
    let writer = open(config.clone()).await.unwrap();
    writer
        .put(vec![create_test_batch(&schema, 8, 4)])
        .await
        .unwrap();
    writer.abort().await.unwrap();

    let result = open(ShardWriterConfig {
        max_memtable_rows: max_rows.unwrap_or(config.max_memtable_rows),
        max_memtable_batches: max_batches.unwrap_or(config.max_memtable_batches),
        max_memtable_size: max_bytes.unwrap_or(config.max_memtable_size),
        ..config.clone()
    })
    .await;
    match result {
        Ok(writer) => {
            assert!(max_rows.is_none() && max_batches.is_none());
            assert_eq!(writer.memtable_stats().await.unwrap().row_count, 12);
            writer.abort().await.unwrap();
        }
        Err(error) => {
            assert!(max_rows.is_some() || max_batches.is_some());
            assert!(matches!(error, Error::IO { .. }), "{error}");
            assert!(
                error.to_string().contains("continues generation"),
                "{error}"
            );
        }
    }

    let writer = open(config).await.unwrap();
    writer
        .force_freeze_active()
        .await
        .unwrap()
        .wait()
        .await
        .unwrap();
    assert_eq!(
        read_sstable_ids_via_lsm(&writer, schema, &base_uri, shard_id, None).await,
        (0..12).collect::<Vec<_>>()
    );
    writer.close().await.unwrap();
}

#[rstest]
#[case::rows(Some(4), None, None)]
#[case::batches(None, Some(1), None)]
#[case::bytes(None, None, Some(1))]
#[tokio::test]
async fn test_replay_generation_lookahead_missing_pre_fence_entry_does_not_flush(
    #[case] max_rows: Option<usize>,
    #[case] max_batches: Option<usize>,
    #[case] max_bytes: Option<usize>,
) {
    let (_, _, base_uri, _temp_dir) = create_local_store().await;
    let (params, controls) = observable_store_params();
    let (store, base_path) =
        Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), &base_uri, &params)
            .await
            .unwrap();
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();
    let config = memtable_config_with_pk(shard_id);
    let open = |config| {
        ShardWriter::open(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            config,
            schema.clone(),
            vec![],
        )
    };
    let manifest_store = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 2);
    let (epoch, _) = manifest_store.claim_epoch(0).await.unwrap();
    let wal_dir = shard_wal_path(&base_path, "", &shard_id);
    for (position, start) in [(1, 0), (2, 4)] {
        let bytes =
            serialize_appender_batches(&[create_test_batch(&schema, start, 4)], epoch, None, None)
                .unwrap();
        store
            .put(&wal_dir.clone().join(wal_entry_filename(position)), &bytes)
            .await
            .unwrap();
    }
    let stamped_path = wal_dir.clone().join(wal_entry_filename(3));
    let stamped_bytes =
        serialize_appender_batches(&[create_test_batch(&schema, 8, 4)], epoch, Some(1), None)
            .unwrap();
    store.put(&stamped_path, &stamped_bytes).await.unwrap();

    // Hide the stamp after discovery places the startup fence, leaving a known
    // pre-fence gap rather than a legitimate end of the WAL.
    let (replay_started, resume_replay) =
        controls.hold_next_full_get(wal_dir.clone().join(wal_entry_filename(1)));
    let (result, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(
            open(ShardWriterConfig {
                max_memtable_rows: max_rows.unwrap_or(config.max_memtable_rows),
                max_memtable_batches: max_batches.unwrap_or(config.max_memtable_batches),
                max_memtable_size: max_bytes.unwrap_or(config.max_memtable_size),
                ..config.clone()
            }),
            async {
                replay_started.await.unwrap();
                assert!(
                    store
                        .exists(&wal_dir.join(wal_entry_filename(4)))
                        .await
                        .unwrap()
                );
                store.delete(&stamped_path).await.unwrap();
                resume_replay.send(false).unwrap();
            }
        )
    })
    .await
    .expect("replay must fail at the missing pre-fence entry");
    let error = result.err().expect("a pre-fence gap must fail replay");
    assert!(matches!(error, Error::IO { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("missing entry at position 3 at or before fence sentinel 4"),
        "{error}"
    );
    let manifest = manifest_store.refresh_latest().await.unwrap().unwrap();
    assert!(manifest.sstables.is_empty());
    assert_eq!(manifest.current_generation, 1);
    assert_eq!(manifest.replay_after_wal_entry_position, 0);

    // Restoring the transiently missing stamp and the original limits must
    // recover every acknowledged row, including those assigned generation 1.
    store.put(&stamped_path, &stamped_bytes).await.unwrap();
    let writer = open(config).await.unwrap();
    writer
        .force_freeze_active()
        .await
        .unwrap()
        .wait()
        .await
        .unwrap();
    assert_eq!(
        read_sstable_ids_via_lsm(&writer, schema, &base_uri, shard_id, None).await,
        (0..12).collect::<Vec<_>>()
    );
    writer.close().await.unwrap();
}

/// A later stamp does not identify where the unstamped prefix was split.
/// Publishing an arbitrary prefix can make even the original row cap too small
/// for the rows left in the next generation.
#[tokio::test]
async fn test_replay_lower_limit_preserves_original_generation_capacity() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();
    let config = ShardWriterConfig {
        max_memtable_rows: 6,
        ..memtable_config_with_pk(shard_id)
    };
    let open = |config| {
        ShardWriter::open(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            config,
            schema.clone(),
            vec![],
        )
    };
    let writer = open(config.clone()).await.unwrap();
    let epoch = writer.epoch;
    writer.abort().await.unwrap();

    let manifest_store = Arc::new(ShardManifestStore::new(
        store.clone(),
        &base_path,
        "",
        shard_id,
        2,
    ));
    let appender = WalAppender::with_claimed_epoch(
        store.clone(),
        base_path.clone(),
        "",
        shard_id,
        manifest_store.clone(),
        epoch,
        0,
        WalRetryConfig::default(),
    );
    // Six WAL-only rows were replayed into generation 1. A subsequent put
    // rotated to generation 2, but generation 1's flush did not publish before
    // the crash. Splitting after just two rows would strand eight in generation 2.
    for (start, rows, generation) in [(0, 2, None), (2, 4, None), (6, 4, Some(2))] {
        appender
            .append_for_generation(vec![create_test_batch(&schema, start, rows)], generation, 0)
            .await
            .unwrap();
    }

    let error = open(ShardWriterConfig {
        max_memtable_rows: 4,
        ..config.clone()
    })
    .await
    .err()
    .expect("a smaller cap must not split the unstamped prefix");
    assert!(matches!(error, Error::IO { .. }), "{error}");
    assert!(
        error.to_string().contains("continues generation 1"),
        "{error}"
    );
    let manifest = manifest_store.latest().await.unwrap().unwrap();
    assert!(manifest.sstables.is_empty());
    assert_eq!(manifest.current_generation, 1);
    assert_eq!(manifest.replay_after_wal_entry_position, 0);

    let writer = open(config).await.unwrap();
    writer
        .force_freeze_active()
        .await
        .unwrap()
        .wait()
        .await
        .unwrap();
    assert_eq!(writer.manifest().await.unwrap().unwrap().sstables.len(), 2);
    assert_eq!(
        read_sstable_ids_via_lsm(&writer, schema, &base_uri, shard_id, None).await,
        (0..10).collect::<Vec<_>>()
    );
    writer.close().await.unwrap();
}

/// A lower-epoch pipelined stamp is not a boundary for acknowledged serial
/// entries, even when lookahead encounters it before replay loads the anchor.
#[tokio::test]
async fn test_replay_generation_lookahead_skips_boundary_epoch_orphans() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();
    let manifest_store = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 2);
    let (serial_epoch, _) = manifest_store.claim_epoch(0).await.unwrap();
    let (orphan_epoch, _) = manifest_store.claim_epoch(0).await.unwrap();
    let (boundary_epoch, _) = manifest_store.claim_epoch(0).await.unwrap();
    let wal_dir = shard_wal_path(&base_path, "", &shard_id);
    for (position, epoch, generation, is_pipelined, start, rows) in [
        (1, boundary_epoch, Some(1), false, 100, 1),
        (2, serial_epoch, None, false, 0, 4),
        (3, serial_epoch, None, false, 4, 4),
        (4, orphan_epoch, Some(2), true, 100, 4),
    ] {
        let batches = [create_test_batch(&schema, start, rows)];
        let bytes = if is_pipelined {
            serialize_pipelined_appender_batches(&batches, epoch, generation, None).unwrap()
        } else {
            serialize_appender_batches(&batches, epoch, generation, None).unwrap()
        };
        store
            .put(&wal_dir.clone().join(wal_entry_filename(position)), &bytes)
            .await
            .unwrap();
    }
    manifest_store
        .commit_update(boundary_epoch, |current| ShardManifest {
            version: current.next_version(),
            replay_after_wal_entry_position: 1,
            wal_entry_position_last_seen: 1,
            current_generation: 2,
            ..current.clone()
        })
        .await
        .unwrap();

    let writer = ShardWriter::open(
        store,
        base_path,
        base_uri.clone(),
        ShardWriterConfig {
            max_memtable_rows: 4,
            ..memtable_config_with_pk(shard_id)
        },
        schema.clone(),
        vec![],
    )
    .await
    .expect("an orphan stamp must not stop size-based rotation of WAL-only rows");
    assert_eq!(writer.memtable_stats().await.unwrap().row_count, 4);
    writer
        .force_freeze_active()
        .await
        .unwrap()
        .wait()
        .await
        .unwrap();
    assert_eq!(writer.manifest().await.unwrap().unwrap().sstables.len(), 2);
    assert_eq!(
        read_sstable_ids_via_lsm(&writer, schema, &base_uri, shard_id, None).await,
        (0..8).collect::<Vec<_>>()
    );
    writer.close().await.unwrap();
}

/// Replay-on-open recovers durable WAL entries that were never flushed
/// to a Lance generation. Setup: writer A durably writes batches, drops
/// without close (so MemTable freeze never runs); writer B reopens and
/// must see A's rows in its MemTable scan.
#[tokio::test]
async fn test_memtable_replay_recovers_unflushed_writes() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();

    // Writer A: write two durable batches, then drop without close.
    // The WAL files persist; the in-memory MemTable does not.
    {
        let writer_a = ShardWriter::open(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            memtable_config_with_pk(shard_id),
            schema.clone(),
            vec![],
        )
        .await
        .unwrap();
        writer_a
            .put(vec![create_test_batch(&schema, 0, 5)])
            .await
            .unwrap();
        writer_a
            .put(vec![create_test_batch(&schema, 100, 3)])
            .await
            .unwrap();
        // intentionally drop without close()
    }

    // Writer B reopens. Replay must rehydrate A's two batches into the
    // active MemTable.
    let writer_b = ShardWriter::open(
        store,
        base_path,
        base_uri,
        memtable_config_with_pk(shard_id),
        schema,
        vec![],
    )
    .await
    .unwrap();

    let stats = writer_b.memtable_stats().await.unwrap();
    assert_eq!(
        stats.row_count, 8,
        "expected replay to insert 5 + 3 = 8 rows, got {}",
        stats.row_count
    );
    assert_eq!(
        stats.batch_count, 2,
        "expected replay to insert 2 batches, got {}",
        stats.batch_count
    );

    writer_b.close().await.unwrap();
}

/// A failing flush is retried before any later generation publishes, so no
/// accepted row is lost to a crash once it lands.
#[tokio::test]
async fn a_failing_flush_is_retried_before_any_later_generation() {
    let (store, base_path, controls) = failing_memory_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        "memory:///",
        memtable_config_with_pk(shard_id),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();

    writer
        .put(vec![create_test_batch(&schema, 0, 5)])
        .await
        .unwrap();
    controls.fail_writes_under("_gen_1/");
    let first = writer.force_freeze_active().await.unwrap();
    writer
        .put(vec![create_test_batch(&schema, 100, 3)])
        .await
        .unwrap();
    let second = writer.force_freeze_active().await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let manifest = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 2)
        .latest()
        .await
        .unwrap()
        .unwrap();
    assert!(
        manifest.sstables.is_empty(),
        "nothing publishes while generation 1 fails"
    );

    controls.clear_write_failures();
    first.wait().await.unwrap();
    second.wait().await.unwrap();
    // Crash: drop without close.
    drop(writer);

    let manifest = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 2)
        .latest()
        .await
        .unwrap()
        .unwrap();
    let generations: Vec<u64> = manifest.sstables.iter().map(|s| s.generation).collect();
    assert_eq!(generations, vec![1, 2]);
    assert_eq!(
        rows_after_reopen(&store, &base_path, shard_id, &schema).await,
        5 + 3
    );
}

/// Each failed flush attempt is counted in the stats and reported to the
/// observer, so a stuck generation is visible before backpressure builds.
#[tokio::test]
async fn failed_flush_attempts_are_counted_and_observed() {
    #[derive(Debug, Default)]
    struct FailureObserver {
        failed_generations: std::sync::Mutex<Vec<u64>>,
    }

    impl WalObserver for FailureObserver {
        fn on_memtable_flush_failure(&self, generation: u64, _error: &Error) {
            self.failed_generations.lock().unwrap().push(generation);
        }
    }

    let (store, base_path, controls) = failing_memory_store().await;
    let schema = schema_with_pk();
    let observer = Arc::new(FailureObserver::default());
    let sink: Arc<dyn WalObserver> = observer.clone();
    let config = ShardWriterConfig {
        observer: Some(sink),
        ..memtable_config_with_pk(Uuid::new_v4())
    };
    let writer = ShardWriter::open(
        store,
        base_path,
        "memory:///",
        config,
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();

    writer
        .put(vec![create_test_batch(&schema, 0, 5)])
        .await
        .unwrap();
    controls.fail_writes_under("_gen_1/");
    let _first = writer.force_freeze_active().await.unwrap();

    tokio::time::timeout(Duration::from_secs(5), async {
        while writer.stats().memtable_flush_failures == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the failed flush attempt should be counted");
    assert_eq!(writer.stats().memtable_flush_count, 0);
    let failed_generations = observer.failed_generations.lock().unwrap().clone();
    assert!(!failed_generations.is_empty());
    assert!(failed_generations.iter().all(|&generation| generation == 1));

    assert!(writer.close().await.is_err());
}

/// Close stops retrying a failing flush without publishing a later
/// generation, so the next open replays every row.
#[tokio::test]
async fn close_gives_up_on_a_failing_flush_and_replay_recovers_it() {
    let (store, base_path, controls) = failing_memory_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        "memory:///",
        memtable_config_with_pk(shard_id),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();

    writer
        .put(vec![create_test_batch(&schema, 0, 5)])
        .await
        .unwrap();
    controls.fail_writes_under("_gen_1/");
    let _first = writer.force_freeze_active().await.unwrap();
    writer
        .put(vec![create_test_batch(&schema, 100, 3)])
        .await
        .unwrap();
    assert!(writer.close().await.is_err());

    controls.clear_write_failures();
    let manifest = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 2)
        .latest()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.current_generation, 1);
    assert!(manifest.sstables.is_empty());
    assert_eq!(
        rows_after_reopen(&store, &base_path, shard_id, &schema).await,
        5 + 3
    );
}

/// A close that fails while draining the active memtable's indexes still
/// stops retrying a failing flush.
#[tokio::test]
async fn close_failing_before_the_flush_stops_flush_retries() {
    let (store, base_path, controls) = failing_memory_store().await;
    let schema = schema_with_pk();
    let writer = ShardWriter::open(
        store,
        base_path,
        "memory:///",
        memtable_config_with_pk(Uuid::new_v4()),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();

    writer
        .put(vec![create_test_batch(&schema, 0, 5)])
        .await
        .unwrap();
    controls.fail_writes_under("_gen_1/");
    let _first = writer.force_freeze_active().await.unwrap();
    writer
        .put_no_wait(vec![create_test_batch(&schema, 100, 3)])
        .await
        .unwrap();
    let stop_flush_retries = match &writer.mode {
        WriterMode::MemTable { writer_state, .. } => writer_state.stop_flush_retries.clone(),
        WriterMode::WalOnly { .. } => unreachable!("opened in memtable mode"),
    };
    writer
        .wal_flusher
        .poison(&Error::io("injected index apply failure"));

    let error = writer.close().await.unwrap_err();
    assert!(
        error.to_string().contains("injected index apply failure"),
        "{error}"
    );
    assert!(stop_flush_retries.is_cancelled());
}

/// Replayed batches are already WAL-durable, so the first flush after a
/// reopen must not re-append them to the WAL or re-insert them into the
/// indexes. Before replay stamped the durability cursor it stayed at
/// "nothing flushed", so the next flush re-covered `[0, end)`: it appended
/// the already-durable rows a second time *and* re-indexed them. None of
/// the in-memory indexes is idempotent, so an indexed PK lookup returned
/// the row twice while a full scan still looked healthy.
#[tokio::test]
async fn test_replay_does_not_reappend_or_reindex() {
    use crate::dataset::mem_wal::wal::WalTailer;

    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();

    // Writer A: two durable batches (5 + 3 = 8 rows), dropped without close.
    {
        let writer_a = ShardWriter::open(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            memtable_config_with_pk(shard_id),
            schema.clone(),
            vec![],
        )
        .await
        .unwrap();
        writer_a
            .put(vec![create_test_batch(&schema, 0, 5)])
            .await
            .unwrap();
        writer_a
            .put(vec![create_test_batch(&schema, 100, 3)])
            .await
            .unwrap();
    }

    // Writer B reopens and replays A's two batches.
    let writer_b = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri,
        memtable_config_with_pk(shard_id),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();

    let stats = writer_b.memtable_stats().await.unwrap();
    assert_eq!(stats.batch_count, 2);
    assert_eq!(
        stats.durable_batch_count, 2,
        "replayed batches came from the WAL, so the durability cursor must already cover them"
    );

    // One more durable put. Its flush must cover only the new batch.
    writer_b
        .put(vec![create_test_batch(&schema, 200, 2)])
        .await
        .unwrap();

    let tailer = WalTailer::new(store, base_path, "", shard_id);
    let first = tailer.first_position().await.unwrap();
    let next = tailer.next_position().await.unwrap();
    let mut wal_rows = 0;
    for position in first..next {
        if let Some(entry) = tailer.read_entry(position).await.unwrap() {
            wal_rows += entry.batches.iter().map(|b| b.num_rows()).sum::<usize>();
        }
    }
    assert_eq!(
        wal_rows, 10,
        "WAL must hold 8 replayed + 2 new rows; a re-covering flush re-appends the replayed 8"
    );

    // The indexed arm must not see a replayed row twice.
    let mut scanner = writer_b.scan().await.unwrap();
    scanner.filter("id = 0").unwrap();
    let hit = scanner.try_into_batch().await.unwrap();
    assert_eq!(
        hit.num_rows(),
        1,
        "indexed PK lookup returned the replayed row more than once"
    );

    let all = writer_b
        .scan()
        .await
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(all.num_rows(), 10);

    writer_b.close().await.unwrap();
}

/// A writer with no flush interval cannot bound when a put reaches the WAL,
/// in either mode: a small put may not cross the size threshold, and without
/// an interval neither the write path nor ticker drives its WAL append. A
/// durable put would hang; a non-durable put would sit outside the WAL longer
/// than cleanup's MemWAL `_blobs/` margin.
#[rstest]
#[case::durable_memtable(true, true, None)]
#[case::durable_wal_only(true, false, None)]
#[case::non_durable_memtable(false, true, None)]
#[case::non_durable_wal_only(false, false, None)]
#[case::zero_interval(false, true, Some(Duration::ZERO))]
#[tokio::test]
async fn test_open_rejects_writer_without_a_ticker(
    #[case] durable_write: bool,
    #[case] enable_memtable: bool,
    #[case] max_wal_flush_interval: Option<Duration>,
) {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();

    let config = ShardWriterConfig {
        durable_write,
        enable_memtable,
        max_wal_flush_interval,
        ..memtable_config_with_pk(shard_id)
    };

    let Err(err) = ShardWriter::open(store, base_path, base_uri, config, schema, vec![]).await
    else {
        panic!("a writer with no flush ticker must be rejected");
    };
    assert!(
        err.to_string().contains("max_wal_flush_interval"),
        "the error must name the knob, got: {err}"
    );
}

#[tokio::test]
async fn test_open_rejects_max_wal_flush_interval_above_limit() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();

    let too_long = crate::dataset::mem_wal::MAX_WAL_FLUSH_INTERVAL + Duration::from_secs(1);
    let config = ShardWriterConfig {
        max_wal_flush_interval: Some(too_long),
        ..memtable_config_with_pk(shard_id)
    };

    let Err(err) = ShardWriter::open(store, base_path, base_uri, config, schema, vec![]).await
    else {
        panic!("max_wal_flush_interval above MAX_WAL_FLUSH_INTERVAL must be rejected");
    };
    assert!(
        matches!(err, lance_core::Error::InvalidInput { .. }),
        "expected InvalidInput, got: {err:?}"
    );
    assert!(
        err.to_string().contains("max_wal_flush_interval"),
        "expected error to name the setting, got: {err}"
    );
}

/// WAL entries must be appended in global batch-position order across a
/// memtable rotation, because append order *is* primary-key recency order.
///
/// `WalAppender::append` assigns each entry's position from its own counter,
/// in call order. Replay walks those positions ascending and assigns row
/// positions in that order. Primary-key recency is "newest visible row
/// position wins". So an out-of-order append silently inverts dedup after a
/// crash — the stale row wins — and a full scan cannot see it.
///
/// The hazard is the background ticker. If it resolved to "whatever memtable
/// is active" rather than to the oldest store still owing an append, a tick
/// enqueued before a freeze but handled after it would append the *incoming*
/// memtable's batches ahead of the outgoing memtable's tail. So the target is
/// resolved from the durability cursor, not from wall-clock timing.
#[tokio::test]
async fn test_wal_append_order_preserves_pk_recency_across_rotation() {
    use crate::dataset::mem_wal::wal::WalTailer;

    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();

    // Two batches per memtable, so the second put fills it and rotates.
    let config = ShardWriterConfig {
        max_memtable_batches: 2,
        ..memtable_config_with_pk(shard_id)
    };

    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri,
        config,
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();

    // Memtable 1: ids 7 then 20 (the second fills it and triggers the freeze).
    writer
        .put(vec![create_test_batch(&schema, 7, 1)])
        .await
        .unwrap();
    writer
        .put(vec![create_test_batch(&schema, 20, 1)])
        .await
        .unwrap();
    // Memtable 2 overwrites id=7 with a newer row. Its append must land in the
    // WAL *after* memtable 1's, or replay would resolve id=7 to the stale copy.
    writer
        .put(vec![create_test_batch(&schema, 30, 1)])
        .await
        .unwrap();
    writer.close().await.unwrap();

    // Walk the WAL in entry order and collect the ids as replay would see them.
    let tailer = WalTailer::new(store, base_path, "", shard_id);
    let first = tailer.first_position().await.unwrap();
    let next = tailer.next_position().await.unwrap();
    let mut ids: Vec<i32> = Vec::new();
    for position in first..next {
        let Some(entry) = tailer.read_entry(position).await.unwrap() else {
            continue;
        };
        for batch in &entry.batches {
            let column = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            ids.extend((0..column.len()).map(|i| column.value(i)));
        }
    }

    assert_eq!(
        ids,
        vec![7, 20, 30],
        "WAL entries must follow global batch-position order; memtable 1's rows must \
         precede memtable 2's, or replay inverts primary-key recency"
    );
}

/// An index spec that disagrees with the schema fails `open()` outright.
/// It must not be allowed to accept writes: the insert would fail
/// deterministically on every batch, including batches replayed from the
/// WAL, so once a row was durable the shard could never reopen. Before this
/// check, an FTS index on a non-Utf8 column silently indexed nothing and the
/// shard reported healthy.
#[tokio::test]
async fn test_open_rejects_index_config_that_disagrees_with_schema() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();

    // `id` is Int32, not a string column.
    let bad_fts = MemIndexSpec::fts("bad_fts", 0, "id");

    let Err(err) = ShardWriter::open(
        store,
        base_path,
        base_uri,
        memtable_config_with_pk(shard_id),
        schema,
        vec![bad_fts],
    )
    .await
    else {
        panic!("open must reject an FTS index on a non-Utf8 column");
    };

    let message = err.to_string();
    assert!(
        message.contains("bad_fts") && message.contains("Utf8"),
        "error must name the index and the constraint, got: {message}"
    );
}

/// Replay is a no-op on a fresh shard: the MemTable starts empty.
#[tokio::test]
async fn test_memtable_replay_no_op_on_fresh_shard() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();

    let writer = ShardWriter::open(
        store,
        base_path,
        base_uri,
        memtable_config_with_pk(shard_id),
        schema,
        vec![],
    )
    .await
    .unwrap();
    let stats = writer.memtable_stats().await.unwrap();
    assert_eq!(stats.row_count, 0);
    assert_eq!(stats.batch_count, 0);
    writer.close().await.unwrap();
}

/// Regression for the OSS-WAL compactor-drain bug: after a flush
/// records its generation in the manifest and an external compactor
/// later drains `sstables` back to empty (the legitimate
/// outcome after compacting the SSTable into the base table), reopening
/// the writer must not re-replay the already-flushed WAL entry into
/// the active memtable.
///
/// Under the pre-fix logic, replay disambiguated "fresh shard" from
/// "flushed-then-compacted" with `sstables.is_empty()`,
/// which collapsed both cases into start-at-0. With 1-based WAL
/// positions and a default cursor of 0 meaning "no flush stamped",
/// the flush-then-drain sequence leaves `replay_after_wal_entry_position`
/// pinned at the flushed position, so replay correctly starts past it.
#[tokio::test]
async fn test_memtable_replay_skips_entries_after_external_compaction() {
    use crate::dataset::mem_wal::ShardManifestStore;

    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();

    // Writer A: write 5 rows, close (forces a flush of the active
    // memtable). The manifest now records an SSTable and
    // pins `replay_after_wal_entry_position` to the covered WAL entry.
    {
        let writer_a = ShardWriter::open(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            memtable_config_with_pk(shard_id),
            schema.clone(),
            vec![],
        )
        .await
        .unwrap();
        writer_a
            .put(vec![create_test_batch(&schema, 0, 5)])
            .await
            .unwrap();
        writer_a.close().await.unwrap();
    }

    // Simulate an external compactor compacting the SSTable.
    // into the base table: drain `sstables` to empty via a
    // direct manifest commit. The cursor stays where the flush put it.
    let manifest_store = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 2);
    let pre = manifest_store.latest().await.unwrap().unwrap();
    assert!(
        !pre.sstables.is_empty(),
        "writer A's close() should have stamped an SSTable"
    );
    let cursor_at_flush = pre.replay_after_wal_entry_position;
    let old_generation_uri = format!(
        "{}/_mem_wal/{}/{}",
        base_uri.trim_end_matches('/'),
        shard_id,
        pre.sstables[0].path
    );
    assert!(Dataset::open(&old_generation_uri).await.is_ok());
    assert!(
        cursor_at_flush >= 1,
        "expected cursor to land on a 1-based WAL position after flush, got {cursor_at_flush}"
    );
    // Bump the epoch (claim_epoch) so we can commit_update without
    // being fenced; this also mirrors how a compactor process would
    // hold its own writer claim.
    let (compactor_epoch, _) = manifest_store.claim_epoch(pre.shard_spec_id).await.unwrap();
    manifest_store
        .commit_update(compactor_epoch, |current| ShardManifest {
            version: current.next_version(),
            sstables: vec![],
            ..current.clone()
        })
        .await
        .unwrap();
    let post = manifest_store.latest().await.unwrap().unwrap();
    assert!(
        post.sstables.is_empty(),
        "compactor drain should have left sstables empty"
    );
    assert_eq!(
        post.replay_after_wal_entry_position, cursor_at_flush,
        "compactor must not touch the replay cursor"
    );

    // Writer B reopens. Pre-fix: replay saw sstables empty,
    // restarted at WAL position 0, and re-inserted writer A's rows.
    // Post-fix: replay starts at cursor + 1, finds no entry, and the
    // memtable stays empty.
    let writer_b = ShardWriter::open(
        store,
        base_path,
        base_uri,
        memtable_config_with_pk(shard_id),
        schema,
        vec![],
    )
    .await
    .unwrap();
    assert!(
        Dataset::open(&old_generation_uri).await.is_ok(),
        "writer reopen removed an SSTable retained by the older shard manifest"
    );
    let stats = writer_b.memtable_stats().await.unwrap();
    assert_eq!(
        stats.row_count, 0,
        "memtable must not re-replay compacted WAL entries; got {} rows",
        stats.row_count
    );
    assert_eq!(stats.batch_count, 0);
    writer_b.close().await.unwrap();
}

/// A memtable frozen after its batches were appended, but before the
/// writer state recorded that append, flushes with a covered position
/// short of the append. Reopen replays that entry and skips it by its
/// generation, restoring only the generation after it.
#[tokio::test]
async fn test_reopen_after_flush_with_stale_covered_position() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();
    // Appends happen only when the test drives them: the ticker does not
    // fire during the test.
    let config = ShardWriterConfig {
        durable_write: false,
        max_wal_flush_interval: Some(crate::dataset::mem_wal::MAX_WAL_FLUSH_INTERVAL),
        max_memtable_rows: COVERED_TEST_ROW_CAP,
        ..memtable_config_with_pk(shard_id)
    };

    let writer_a = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        config.clone(),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();
    writer_a
        .put(vec![create_test_batch(&schema, 0, 4)])
        .await
        .unwrap();
    append_active_without_state_update(&writer_a).await;
    // The freeze finds nothing left to append, so it triggers no append
    // whose position it could take.
    writer_a.force_freeze_active().await.unwrap();
    writer_a.wait_for_flush_drain().await.unwrap();

    let manifest = writer_a.manifest().await.unwrap().unwrap();
    assert_eq!(
        manifest.replay_after_wal_entry_position, 0,
        "the covered position must miss WAL entry 1 for reopen to replay it"
    );

    // Fill the next generation to just under the cap, then crash.
    writer_a
        .put(vec![create_test_batch(&schema, 100, 14)])
        .await
        .unwrap();
    append_active_without_state_update(&writer_a).await;
    writer_a.abort().await.unwrap();
    drop(writer_a);

    let writer_b = ShardWriter::open(
        store,
        base_path,
        base_uri.clone(),
        config,
        schema.clone(),
        vec![],
    )
    .await
    .expect("a shard reopened with the config it was written under must open");

    assert_eq!(
        writer_b.memtable_stats().await.unwrap().row_count,
        14,
        "replay must restore only the unflushed generation"
    );
    assert_eq!(
        read_sstable_ids_via_lsm(&writer_b, schema, &base_uri, shard_id, None).await,
        (0..4).collect::<Vec<_>>()
    );
    writer_b.close().await.unwrap();
}

/// Past the generation replay starts from, WAL generations only move
/// forward; an entry whose generation goes backwards fails the open.
#[tokio::test]
async fn test_replay_rejects_backwards_generation() {
    use crate::dataset::mem_wal::ShardManifestStore;

    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();
    let config = memtable_config_with_pk(shard_id);

    let writer_a = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        config.clone(),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();
    let manifest = writer_a.manifest().await.unwrap().unwrap();
    let base_generation = manifest.current_generation;
    let epoch = writer_a.epoch;
    writer_a.abort().await.unwrap();
    drop(writer_a);

    let manifest_store = Arc::new(ShardManifestStore::new(
        store.clone(),
        &base_path,
        "",
        shard_id,
        2,
    ));
    let appender = WalAppender::with_claimed_epoch(
        store.clone(),
        base_path.clone(),
        "",
        shard_id,
        manifest_store,
        epoch,
        0,
        WalRetryConfig::default(),
    );
    for (start_id, generation) in [
        (0, base_generation),
        (10, base_generation + 1),
        (20, base_generation),
    ] {
        appender
            .append_for_generation(
                vec![create_test_batch(&schema, start_id, 2)],
                Some(generation),
                0,
            )
            .await
            .unwrap();
    }

    let err = ShardWriter::open(store, base_path, base_uri, config, schema, vec![])
        .await
        .map(|_| ())
        .expect_err("a WAL generation going backwards must fail the open");
    assert!(
        err.to_string().contains("below the generation"),
        "unexpected error: {err}"
    );
}

/// Replay aborts the open with a clear fence error if it encounters a
/// WAL entry written with an epoch strictly greater than ours. Simulate
/// the race where another writer wrote an entry with a higher epoch
/// between our `claim_epoch` and our replay by injecting a high-epoch
/// entry directly via `WalAppender::with_claimed_epoch` (which
/// bypasses `claim_epoch` and so does not bump the manifest).
#[tokio::test]
async fn test_memtable_replay_fenced_aborts_open() {
    use crate::dataset::mem_wal::ShardManifestStore;

    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = schema_with_pk();
    let shard_id = Uuid::new_v4();

    // Writer A: write one durable batch (claims epoch 1, writes entry at position 1).
    {
        let writer_a = ShardWriter::open(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            memtable_config_with_pk(shard_id),
            schema.clone(),
            vec![],
        )
        .await
        .unwrap();
        writer_a
            .put(vec![create_test_batch(&schema, 0, 1)])
            .await
            .unwrap();
        // drop without close
    }

    // Inject a WAL entry written with epoch 100 — far above whatever
    // claim_epoch will hand the next opener. The manifest is not
    // updated since we use `with_claimed_epoch` directly.
    let manifest_store = Arc::new(ShardManifestStore::new(
        store.clone(),
        &base_path,
        "",
        shard_id,
        2,
    ));
    let high_epoch_appender = WalAppender::with_claimed_epoch(
        store.clone(),
        base_path.clone(),
        "",
        shard_id,
        manifest_store,
        100,
        // hint seed irrelevant; the real position counter is discovered
        // lazily on the first append.
        0,
        WalRetryConfig::default(),
    );
    high_epoch_appender
        .append(vec![create_test_batch(&schema, 999, 1)])
        .await
        .unwrap();

    // Writer B opens. claim_epoch returns 2 (manifest's writer_epoch
    // was 1 before this open). Replay reads the injected entry, sees
    // epoch 100 > 2, and aborts with a fence error.
    let result = ShardWriter::open(
        store,
        base_path,
        base_uri,
        memtable_config_with_pk(shard_id),
        schema,
        vec![],
    )
    .await;
    let Err(err) = result else {
        panic!("expected open to fail with fence error during replay");
    };
    // Assert the *typed* fence reason, not just the message: a regression
    // reverting this to `Error::io` would still carry a message containing
    // "fenced" and slip past a string check, but must not report a
    // `FenceReason`.
    assert_eq!(
        err.fence_reason(),
        Some(FenceReason::PeerClaimedEpoch),
        "replay must abort with a typed peer-fence error, got: {err}"
    );
    let msg = err.to_string();
    assert!(
        msg.contains("WAL replay aborted") && msg.contains("fenced"),
        "unexpected error: {msg}"
    );
}

#[tokio::test]
async fn prefetched_replay_cursor_rejects_claim_after_final_fence_check() {
    let (store, base_path, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let writer = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 2);
    let successor = ShardManifestStore::new(store, &base_path, "", shard_id, 2);
    let (epoch, manifest) = writer.claim_epoch(0).await.unwrap();

    writer.check_fenced(epoch).await.unwrap();
    let cursor_path = shard_manifest_path(&base_path, "", &shard_id)
        .join(manifest_filename(manifest.next_version()));
    let (entered, release) = controls.hold_next_put(cursor_path);
    let publish = ShardWriter::publish_replay_cursor(&writer, &manifest, epoch, 4);
    tokio::pin!(publish);
    tokio::select! {
        result = &mut publish => panic!("cursor CAS was not held: {result:?}"),
        result = entered => result.unwrap(),
    }
    let (next_epoch, _) = successor.claim_epoch(0).await.unwrap();
    assert!(next_epoch > epoch);
    release.send(()).unwrap();

    // The old writer still holds its local manifest. Publishing the cursor
    // loses the CAS and must surface the successor's epoch to the open path.
    let error = publish.await.unwrap_err();
    assert_eq!(error.fence_reason(), Some(FenceReason::PeerClaimedEpoch));
    assert_eq!(
        successor
            .latest()
            .await
            .unwrap()
            .unwrap()
            .wal_entry_position_last_seen,
        manifest.wal_entry_position_last_seen
    );
}

/// Regression: `wal_stats().next_wal_entry_position` must reflect the
/// post-recovery cursor immediately on reopen, not 0 until the first
/// append discovers the tip. Pre-fix the appender's hint was seeded at
/// 0 and only updated after the first successful append, so external
/// monitors saw 0 between open and first put on a shard with prior
/// entries.
#[tokio::test]
async fn test_wal_stats_seeded_from_manifest_on_reopen() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = create_test_schema();
    let shard_id = Uuid::new_v4();

    // First writer creates a shard, writes one entry, closes.
    let writer1 = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        wal_only_config(shard_id),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();
    writer1
        .put(vec![create_test_batch(&schema, 0, 1)])
        .await
        .unwrap();
    writer1.close().await.unwrap();

    // Reopen: stats must reflect the post-recovery cursor immediately,
    // before any put has happened on this writer.
    let writer2 = ShardWriter::open(
        store,
        base_path,
        base_uri,
        wal_only_config(shard_id),
        schema,
        vec![],
    )
    .await
    .unwrap();
    let next = writer2.wal_stats().next_wal_entry_position;
    assert!(
        next >= 1,
        "expected wal_stats to reflect post-recovery cursor (>= 1) on reopen, got {next}"
    );

    writer2.close().await.unwrap();
}

#[tokio::test]
async fn test_replay_recovers_oldest_write_millis_from_wal_entry() {
    use crate::dataset::mem_wal::manifest::ShardManifestStore;
    use crate::dataset::mem_wal::wal::WalTailer;
    use mock_instant::thread_local::MockClock;

    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let schema = create_test_schema();
    let shard_id = Uuid::new_v4();
    let config = ShardWriterConfig {
        shard_id,
        durable_write: true,
        max_wal_buffer_size: 1,
        max_wal_flush_interval: Some(Duration::from_secs(60)),
        ..Default::default()
    };

    let writer1 = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        config.clone(),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();
    writer1
        .put(vec![create_test_batch(&schema, 0, 2)])
        .await
        .unwrap();
    // Simulate a crash before flushing the memtable to an SSTable.
    drop(writer1);

    let wal_entry = WalTailer::new(store.clone(), base_path.clone(), "", shard_id)
        .read_entry(1)
        .await
        .unwrap()
        .expect("WAL entry 1 should exist");

    // Advance the writer clock far past the WAL entry's write time before replay.
    let stamped = wal_entry
        .oldest_write_millis
        .expect("the writer stamps every entry");
    let five_days_later = Duration::from_millis(stamped as u64) + Duration::from_secs(5 * 86_400);
    MockClock::set_system_time(five_days_later);

    let writer2 = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri,
        config,
        schema,
        vec![],
    )
    .await
    .unwrap();
    let flushed = writer2.force_freeze_active().await.unwrap();
    flushed.wait().await.unwrap();
    writer2.close().await.unwrap();

    // Read through `read_version` so the timestamp is verified on persisted protobuf.
    let manifest_store = ShardManifestStore::new(store, &base_path, "", shard_id, 2);
    let latest_version = manifest_store.latest().await.unwrap().unwrap().version;
    let persisted = manifest_store.read_version(latest_version).await.unwrap();
    assert_eq!(persisted.sstables.len(), 1);
    assert_eq!(persisted.sstables[0].oldest_write_millis, Some(stamped),);
}

/// Durable writes dropped WITHOUT `close()` must replay through `HnswMemIndex`
/// into the active MemTable without poisoning or panicking on non-finite,
/// child-null, or Cosine zero-norm vectors, then flush to a valid SSTable.
#[rstest]
#[tokio::test]
async fn test_replay_after_unclosed_drop_recovers_hnsw_with_nonfinite_and_child_nulls(
    #[values(
        lance_linalg::distance::DistanceType::L2,
        lance_linalg::distance::DistanceType::Cosine,
        lance_linalg::distance::DistanceType::Dot
    )]
    metric: lance_linalg::distance::DistanceType,
    #[values(DataType::Float16, DataType::Float32, DataType::Float64)] element_type: DataType,
) {
    use arrow_array::types::Float32Type;

    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let dim = 4;
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false).with_metadata(
            [(
                "lance-schema:unenforced-primary-key".to_string(),
                "true".to_string(),
            )]
            .into(),
        ),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", element_type.clone(), true)),
                dim,
            ),
            true,
        ),
    ]));
    let shard_id = Uuid::new_v4();
    // HNSW does not support Float64, so those vectors are searched by brute force.
    let specs = if element_type == DataType::Float64 {
        vec![]
    } else {
        vec![MemIndexSpec::hnsw("vec_idx", 1, "vector", metric)]
    };
    let config = ShardWriterConfig {
        durable_write: true,
        max_wal_buffer_size: 1,
        max_wal_flush_interval: Some(Duration::from_secs(60)),
        ..memtable_config_with_pk(shard_id)
    };

    let make_batch = |rows: &[(i32, Option<[Option<f32>; 4]>)]| {
        let ids = Int32Array::from_iter_values(rows.iter().map(|(id, _)| *id));
        let vecs = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            rows.iter().map(|(_, v)| *v),
            dim,
        );
        let vectors = arrow::compute::cast(&vecs, schema.field(1).data_type()).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), vectors]).unwrap()
    };

    // Writer A: durable puts across 2 WAL batches, then drop WITHOUT `close()` so
    // no SSTable is flushed and `replay_after_wal_entry_position` stays at 0.
    {
        let writer_a = ShardWriter::open(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            config.clone(),
            schema.clone(),
            specs.clone(),
        )
        .await
        .unwrap();
        writer_a
            .put(vec![make_batch(&[
                (0, Some([Some(f32::NEG_INFINITY); 4])),
                (1, Some([Some(f32::NAN), Some(1.0), Some(0.0), Some(0.0)])),
                (2, Some([Some(0.0); 4])),
                (3, Some([Some(3.0), None, Some(4.0), Some(0.0)])),
                (4, Some([Some(1.0), Some(0.0), Some(0.0), Some(0.0)])),
            ])])
            .await
            .unwrap();
        writer_a
            .put(vec![make_batch(&[
                (5, None),
                (6, Some([Some(f32::INFINITY); 4])),
                (7, Some([Some(0.0), Some(1.0), Some(0.0), Some(0.0)])),
            ])])
            .await
            .unwrap();
        // Intentionally drop without `close()`.
    }

    // Writer B reopens and replays WAL entries into the ACTIVE MemTable.
    let writer_b = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        config,
        schema.clone(),
        specs,
    )
    .await
    .expect("replay of non-finite/null batches into HnswMemIndex must succeed");

    // Confirm recovery happened into the active MemTable (zero flushed SSTables yet).
    if let Some(manifest) = writer_b.manifest().await.unwrap() {
        assert!(
            manifest.sstables.is_empty(),
            "unclosed writer_a must not have flushed SSTables before replay"
        );
    }
    let stats = writer_b.memtable_stats().await.unwrap();
    assert_eq!(
        stats.row_count, 8,
        "all 8 durable rows must be replayed into active MemTable"
    );

    async fn check_lsm(
        writer_ref: &ShardWriter,
        base_uri: &str,
        schema: Arc<ArrowSchema>,
        shard_id: Uuid,
        query: &Float32Array,
        metric: lance_linalg::distance::DistanceType,
    ) {
        use futures::TryStreamExt;

        let in_mem = writer_ref.in_memory_memtable_refs().await.unwrap();
        let snap = match writer_ref.manifest().await.unwrap() {
            Some(m) => {
                let mut s =
                    ShardSnapshot::new(shard_id).with_current_generation(m.current_generation);
                for sst in &m.sstables {
                    s = s.with_sstable(sst.generation, sst.path.clone());
                }
                s
            }
            None => ShardSnapshot::new(shard_id).with_current_generation(1),
        };
        // 1. Full scan preserves all 8 rows.
        let scan_builder = LsmScanner::without_base_table(
            schema.clone(),
            base_uri,
            vec![snap.clone()],
            vec!["id".to_string()],
        )
        .with_in_memory_memtables(shard_id, in_mem.clone());
        let all_batches: Vec<RecordBatch> = scan_builder
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            all_batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            8
        );

        // 2. Vector search returns exact eligible rows without NaN/±inf leaks.
        let knn_builder = || {
            LsmScanner::without_base_table(
                schema.clone(),
                base_uri,
                vec![snap.clone()],
                vec!["id".to_string()],
            )
            .with_in_memory_memtables(shard_id, in_mem.clone())
        };
        let result = knn_builder()
            .nearest("vector", query, 8)
            .unwrap()
            .distance_metric(metric)
            .try_into_batch()
            .await
            .unwrap();
        let mut ids = result["id"]
            .as_primitive::<arrow_array::types::Int32Type>()
            .values()
            .to_vec();
        ids.sort_unstable();
        if metric == lance_linalg::distance::DistanceType::Cosine {
            assert_eq!(ids, vec![3, 4, 7]);
        } else {
            assert_eq!(ids, vec![2, 4, 7]);
        }

        // The same query passes through MemTable brute-force filtering while
        // active, and standard Lance ANN plus refinement once flushed.
        let filtered = knn_builder()
            .nearest("vector", query, 8)
            .unwrap()
            .distance_metric(metric)
            .filter("id >= 4")
            .unwrap()
            .refine(2)
            .try_into_batch()
            .await
            .unwrap();
        let ids = filtered["id"]
            .as_primitive::<arrow_array::types::Int32Type>()
            .values();
        let distances = filtered["_distance"]
            .as_primitive::<arrow_array::types::Float32Type>()
            .values();
        let expected = match metric {
            lance_linalg::distance::DistanceType::L2 => [20.0, 26.0],
            lance_linalg::distance::DistanceType::Cosine => [0.4, 1.0],
            lance_linalg::distance::DistanceType::Dot => [-2.0, 1.0],
            _ => unreachable!(),
        };
        assert_eq!(ids.as_ref(), &[4, 7]);
        for (&actual, expected) in distances.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-5,
                "{metric:?}: {actual} vs {expected}"
            );
        }
    }

    let query = Float32Array::from(vec![3.0_f32, 0.0, 4.0, 0.0]);
    // Verify in-memory active MemTable immediately after WAL replay.
    check_lsm(
        &writer_b,
        &base_uri,
        schema.clone(),
        shard_id,
        &query,
        metric,
    )
    .await;

    // Freeze & flush active MemTable to SSTable, then re-verify over flushed SSTable!
    let handle = writer_b.force_freeze_active().await.unwrap();
    handle.wait().await.unwrap();
    let manifest = writer_b.manifest().await.unwrap().unwrap();
    assert_eq!(manifest.sstables.len(), 1);
    check_lsm(&writer_b, &base_uri, schema, shard_id, &query, metric).await;

    writer_b.close().await.unwrap();
}

/// WAL-only (`enable_memtable: false`) mid-replay rotation with `HnswMemIndex`:
/// rotates and flushes both a mixed finite/non-finite generation and an
/// all-ineligible generation (`FlushOutcome::Skip`) during `ShardWriter::open`,
/// losing zero durable rows and keeping vector search exact.
#[rstest]
#[tokio::test]
async fn test_wal_only_mid_replay_rotation_flushes_mixed_and_all_ineligible_generations(
    #[values(DataType::Float16, DataType::Float32)] element_type: DataType,
) {
    use arrow_array::types::Float32Type;
    use lance_linalg::distance::DistanceType;

    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let dim = 4;
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false).with_metadata(
            [(
                "lance-schema:unenforced-primary-key".to_string(),
                "true".to_string(),
            )]
            .into(),
        ),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", element_type.clone(), true)),
                dim,
            ),
            true,
        ),
    ]));
    let shard_id = Uuid::new_v4();
    let cap = 4usize;
    let specs = vec![MemIndexSpec::hnsw(
        "vec_idx",
        1,
        "vector",
        DistanceType::Dot,
    )];

    let make_batch = |rows: &[(i32, Option<[Option<f32>; 4]>)]| {
        let ids = Int32Array::from_iter_values(rows.iter().map(|(id, _)| *id));
        let vecs = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            rows.iter().map(|(_, v)| *v),
            dim,
        );
        let vectors = arrow::compute::cast(&vecs, schema.field(1).data_type()).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), vectors]).unwrap()
    };

    // Writer A is WAL-only (`enable_memtable: false`, see `replay.rs:561-585`).
    let writer_a_config = ShardWriterConfig {
        enable_memtable: false,
        ..memtable_config_with_pk(shard_id)
    };
    {
        let writer_a = ShardWriter::open(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            writer_a_config,
            schema.clone(),
            vec![],
        )
        .await
        .unwrap();

        // Window 1 (4 rows -> rotates & flushes indexed SSTable gen 1): mixed finite + NaN + child-null.
        writer_a
            .put(vec![make_batch(&[
                (1, Some([Some(1.0), Some(1.0), Some(0.0), Some(0.0)])),
                (2, Some([Some(f32::NAN); 4])),
                (3, Some([Some(2.0), None, Some(0.0), Some(0.0)])),
                (4, Some([Some(0.5), Some(0.5), Some(0.0), Some(0.0)])),
            ])])
            .await
            .unwrap();

        // Window 2 (4 rows -> rotates & flushes ALL-INELIGIBLE `FlushOutcome::Skip` SSTable gen 2!):
        // includes `[+inf, 1.0, 0.0, 0.0]` which under Dot would score `-inf` if flat fallback didn't filter!
        writer_a
            .put(vec![make_batch(&[
                (
                    5,
                    Some([Some(f32::INFINITY), Some(1.0), Some(0.0), Some(0.0)]),
                ),
                (6, Some([Some(f32::NEG_INFINITY); 4])),
                (7, Some([Some(f32::NAN); 4])),
                (8, None),
            ])])
            .await
            .unwrap();

        // Tail (2 rows -> stays in active MemTable gen 3): 1 finite + 1 `+inf`.
        writer_a
            .put(vec![make_batch(&[
                (9, Some([Some(2.0), Some(2.0), Some(0.0), Some(0.0)])),
                (10, Some([Some(f32::INFINITY); 4])),
            ])])
            .await
            .unwrap();
        // Drop without `close()`.
    }

    let writer_b_config = ShardWriterConfig {
        max_memtable_rows: cap,
        ..memtable_config_with_pk(shard_id)
    };
    let writer_b = ShardWriter::open(
        store,
        base_path,
        base_uri.clone(),
        writer_b_config,
        schema.clone(),
        specs,
    )
    .await
    .expect("mid-replay rotation over mixed and all-ineligible generations must succeed");

    let manifest = writer_b.manifest().await.unwrap().unwrap();
    assert_eq!(
        manifest.sstables.len(),
        2,
        "replay must have rotated and flushed both 4-row windows into SSTables"
    );
    let active_stats = writer_b.memtable_stats().await.unwrap();
    assert_eq!(
        active_stats.row_count, 2,
        "2 tail rows must remain in active MemTable"
    );

    // Verify one flushed SSTable built an index and the all-ineligible SSTable skipped index creation.
    let mut indexed_count = 0usize;
    let mut skipped_count = 0usize;
    let mut snap =
        ShardSnapshot::new(shard_id).with_current_generation(manifest.current_generation);
    for sst in &manifest.sstables {
        snap = snap.with_sstable(sst.generation, sst.path.clone());
        let ds = Dataset::open(&format!(
            "{}/_mem_wal/{}/{}",
            base_uri.trim_end_matches('/'),
            shard_id,
            sst.path
        ))
        .await
        .unwrap();
        if ds.load_indices().await.unwrap().is_empty() {
            skipped_count += 1;
        } else {
            indexed_count += 1;
        }
    }
    assert_eq!(indexed_count, 1);
    assert_eq!(skipped_count, 1);

    // Full scan must return all 10 durable rows (zero data loss!).
    let mut all_rows = active_stats.row_count;
    for sstable in &manifest.sstables {
        let gen_uri = format!("{}/_mem_wal/{}/{}", base_uri, shard_id, sstable.path);
        let dataset = Dataset::open(&gen_uri).await.unwrap();
        all_rows += dataset.count_rows(None).await.unwrap();
    }
    assert_eq!(all_rows, 10);

    // The collector sees the indexed L1 generation, the unindexed L1
    // generation and the active HNSW together. Verify plan_search directly,
    // as well as the LsmScanner facade below.
    use crate::dataset::mem_wal::scanner::{LsmDataSourceCollector, LsmVectorSearchPlanner};
    use lance_arrow::FixedSizeListArrayExt;
    let in_mem = writer_b.in_memory_memtable_refs().await.unwrap();
    let query = Float32Array::from(vec![1.0_f32, 1.0, 0.0, 0.0]);
    let fsl = FixedSizeListArray::try_new_from_values(query.clone(), dim).unwrap();
    let collector = LsmDataSourceCollector::without_base_table(&base_uri, vec![snap.clone()])
        .with_in_memory_memtables(shard_id, in_mem.clone());
    let planner = LsmVectorSearchPlanner::new(
        collector,
        vec!["id".to_string()],
        schema.clone(),
        "vector".to_string(),
        DistanceType::Dot,
    );
    let plan = planner
        .plan_search(&fsl, 10, 1, None, true, 1.0)
        .await
        .unwrap();
    let batches = datafusion::physical_plan::collect(plan, Arc::new(Default::default()))
        .await
        .unwrap();
    let ids: Vec<i32> = batches
        .iter()
        .flat_map(|batch| {
            batch["id"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(ids, vec![9, 1, 4]);

    let key: arrow_array::ArrayRef = if element_type == DataType::Float16 {
        let overflow_key = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1e8, 1.0, 0.0, 0.0]),
            dim,
        )
        .unwrap();
        let empty = planner
            .plan_search(&overflow_key, 10, 1, None, true, 1.0)
            .await
            .unwrap();
        let batches = datafusion::physical_plan::collect(empty, Arc::new(Default::default()))
            .await
            .unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);

        let null_key = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [Some([Some(1.0), None, Some(0.0), Some(0.0)])],
            dim,
        );
        let error = planner
            .plan_search(&null_key, 10, 1, None, true, 1.0)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("non-null"), "{error}");

        Arc::new(arrow_array::Float16Array::from(vec![
            half::f16::ONE,
            half::f16::ONE,
            half::f16::ZERO,
            half::f16::ZERO,
        ]))
    } else {
        Arc::new(query)
    };
    let result =
        LsmScanner::without_base_table(schema, &base_uri, vec![snap], vec!["id".to_string()])
            .with_in_memory_memtables(shard_id, in_mem)
            .nearest("vector", key.as_ref(), 10)
            .unwrap()
            .distance_metric(DistanceType::Dot)
            .try_into_batch()
            .await
            .unwrap();
    assert_eq!(
        result["id"]
            .as_primitive::<arrow_array::types::Int32Type>()
            .values()
            .as_ref(),
        &[9, 1, 4],
    );

    writer_b.close().await.unwrap();
}
