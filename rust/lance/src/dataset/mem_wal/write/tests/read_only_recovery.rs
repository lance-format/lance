// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Unit and integration tests for read-only MemWAL shard recovery
//! (`DatasetMemWalExt::recover_mem_wal_shard_read_only` /
//! `recover_mem_wal_shards_read_only`).

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use arrow_array::{
    FixedSizeListArray, Float32Array, Int32Array, Int64Array, RecordBatch, RecordBatchIterator,
    StringArray, StructArray,
};
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use futures::TryStreamExt;
use futures::stream::BoxStream;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::datatypes::Schema as LanceSchema;
use lance_core::{Error, FieldId, Result};
use lance_index::IndexType;
use lance_index::scalar::inverted::InvertedIndexParams;
use lance_index::scalar::registry::{TrainingCriteria, TrainingOrdering};
use lance_index::scalar::{FullTextSearchQuery, ScalarIndexParams};
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::builder::PQBuildParams;
use lance_io::storage::{
    self, BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload,
    ObjectMeta, PaginatedListOptions, PaginatedListResult, Path as ObjectPath, PutMultipartOptions,
    PutOptions, PutPayload, PutResult, RenameOptions, StorageBackend, StorageParams,
};
use lance_linalg::distance::MetricType;
use tokio::sync::Notify;
use uuid::Uuid;

use super::super::replay::{
    RecoveryBudgetController, memtable_ref_accounted_bytes, recover_shard_read_only,
};
use super::super::{ShardWriterConfig, WriterOptions};
use super::integration::{create_test_batch, create_test_schema};
use crate::blob::{BlobArrayBuilder, BlobFieldOptions, blob_field_with_options};
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::mem_wal::index::{
    FlushContext, FlushOutcome, FtsMemIndex, MemIndex, MemIndexBuildContext, MemIndexParams,
    MemIndexPlugin, MemIndexRegistry, MemMatches, MemQuery, ResolveContext, ResolvedIndex,
    RowPosition, SearchContext,
};
use crate::dataset::mem_wal::manifest::ShardManifestStore;
use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
use crate::dataset::mem_wal::memtable::pk_bloom_filter_bytes;
use crate::dataset::mem_wal::scanner::InMemoryMemTables;
use crate::dataset::mem_wal::util::{shard_wal_path, wal_entry_filename};
use crate::dataset::mem_wal::wal::{GENERATION_KEY, WRITER_EPOCH_KEY};
use crate::dataset::mem_wal::{
    DatasetMemWalExt, InitializeMemWalBuilder, LsmScanner, ReadOnlyIndexMode,
    ReadOnlyRecoveryOptions, ReadOnlyShardRecovery, RecoveryMemoryBudget,
    RecoveryMemoryReservation, ShardSnapshot,
};
use crate::dataset::{Dataset, ReadParams, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;

fn pk_id_name_schema() -> Arc<ArrowSchema> {
    let mut id_meta = HashMap::new();
    id_meta.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false).with_metadata(id_meta),
        Field::new("name", DataType::Utf8, true),
    ]))
}

fn id_name_batch(schema: &Arc<ArrowSchema>, rows: &[(i64, &str)]) -> RecordBatch {
    let ids: Vec<i64> = rows.iter().map(|(id, _)| *id).collect();
    let names: Vec<&str> = rows.iter().map(|(_, name)| *name).collect();
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(StringArray::from(names)),
        ],
    )
    .unwrap()
}

fn id_keys_batch(ids: &[i64]) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int64,
            false,
        )])),
        vec![Arc::new(Int64Array::from(ids.to_vec()))],
    )
    .unwrap()
}

async fn create_mem_wal_dataset(
    uri: &str,
    schema: Arc<ArrowSchema>,
    initial: RecordBatch,
) -> Dataset {
    let reader = RecordBatchIterator::new([Ok(initial)], schema);
    let mut dataset = Dataset::write(reader, uri, Some(WriteParams::default()))
        .await
        .unwrap();
    dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    dataset
}

fn snapshot_from_recovery(recovery: &ReadOnlyShardRecovery) -> ShardSnapshot {
    let mut snap = ShardSnapshot::new(recovery.manifest.shard_id)
        .with_spec_id(recovery.manifest.shard_spec_id)
        .with_current_generation(recovery.manifest.current_generation);
    for sst in &recovery.manifest.sstables {
        snap = snap.with_sstable(sst.generation, sst.path.clone());
    }
    snap
}

async fn scan_id_name_rows(
    dataset: Arc<Dataset>,
    recoveries: &[ReadOnlyShardRecovery],
) -> BTreeMap<i64, String> {
    let snapshots: Vec<ShardSnapshot> = recoveries.iter().map(snapshot_from_recovery).collect();
    let mut in_memory: HashMap<Uuid, InMemoryMemTables> = HashMap::new();
    for rec in recoveries {
        if let Some(mem) = &rec.in_memory {
            in_memory.insert(rec.manifest.shard_id, mem.clone());
        }
    }
    let dir_id = dataset
        .mem_wal_index_details()
        .await
        .unwrap()
        .unwrap()
        .dir_id;
    let mut scanner =
        LsmScanner::new(dataset, snapshots, vec!["id".to_string()]).with_mem_wal_dir_id(dir_id);
    for (sid, mems) in in_memory {
        scanner = scanner.with_in_memory_memtables(sid, mems);
    }
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let mut rows = BTreeMap::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            let prev = rows.insert(ids.value(i), names.value(i).to_string());
            assert!(
                prev.is_none(),
                "duplicate primary key {} returned by LsmScanner",
                ids.value(i)
            );
        }
    }
    rows
}

/// Write a raw Arrow IPC WAL entry directly to object storage at `position`.
async fn write_raw_wal_entry(
    dataset: &Dataset,
    shard_id: Uuid,
    position: u64,
    writer_epoch: u64,
    pipelined: bool,
    generation: Option<u64>,
    batches: &[RecordBatch],
) {
    let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
    let storage = dataset.storage(None).await.unwrap();
    let base_path = dataset.branch_location().path;
    let path =
        shard_wal_path(&base_path, &details.dir_id, &shard_id).join(wal_entry_filename(position));

    let base_schema = batches[0].schema();
    let mut metadata = base_schema.metadata().clone();
    let encoded_epoch = if pipelined {
        format!("0{writer_epoch}")
    } else {
        writer_epoch.to_string()
    };
    metadata.insert(WRITER_EPOCH_KEY.to_string(), encoded_epoch);
    if let Some(g) = generation {
        metadata.insert(GENERATION_KEY.to_string(), g.to_string());
    } else {
        metadata.remove(GENERATION_KEY);
    }
    let ipc_schema = Arc::new(ArrowSchema::new_with_metadata(
        base_schema.fields().to_vec(),
        metadata,
    ));

    let mut bytes = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut bytes, &ipc_schema).unwrap();
        for batch in batches {
            let relabeled =
                RecordBatch::try_new(ipc_schema.clone(), batch.columns().to_vec()).unwrap();
            writer.write(&relabeled).unwrap();
        }
        writer.finish().unwrap();
    }
    storage.put(&path, &bytes).await.unwrap();
}

/// Encode a `RecordBatch` in the shard's storage schema (with `_tombstone`).
fn storage_batch(rows: &[(i64, &str, bool)]) -> RecordBatch {
    let mut id_meta = HashMap::new();
    id_meta.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false).with_metadata(id_meta),
        Field::new("name", DataType::Utf8, true),
        Field::new("_tombstone", DataType::Boolean, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))),
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.1))),
            Arc::new(arrow_array::BooleanArray::from_iter(
                rows.iter().map(|r| Some(r.2)),
            )),
        ],
    )
    .unwrap()
}

// =============================================================================
// 1. Unflushed WAL tail & clean flush fast path
// =============================================================================

#[tokio::test]
async fn test_read_only_recovery_unflushed_tail_and_clean_flush() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let dataset =
        create_mem_wal_dataset(uri, schema.clone(), id_name_batch(&schema, &[(1, "base")])).await;
    let shard_id = Uuid::new_v4();

    let writer = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .with_max_wal_flush_interval(Duration::from_millis(5))
        .open()
        .await
        .unwrap();
    writer
        .put(vec![id_name_batch(&schema, &[(2, "unflushed")])])
        .await
        .unwrap();

    // Fresh reader handle recovers unflushed durable row read-only.
    let reader_ds = Arc::new(Dataset::open(uri).await.unwrap());
    let rec = reader_ds
        .recover_mem_wal_shard_read_only(shard_id, ReadOnlyRecoveryOptions::default())
        .await
        .unwrap()
        .expect("shard manifest must exist");
    assert!(rec.in_memory.is_some());
    assert!(rec.resident_bytes() > 0);
    let rows = scan_id_name_rows(reader_ds.clone(), &[rec]).await;
    assert_eq!(
        rows,
        BTreeMap::from([(1, "base".to_string()), (2, "unflushed".to_string())])
    );

    // Clean close flushes SSTable -> read-only recovery allocates 0 memtables.
    writer.close().await.unwrap();
    let rec_clean = reader_ds
        .recover_mem_wal_shard_read_only(shard_id, ReadOnlyRecoveryOptions::default())
        .await
        .unwrap()
        .expect("shard manifest must exist");
    assert!(rec_clean.in_memory.is_none());
    assert_eq!(rec_clean.resident_bytes(), 0);
    let rows_after_flush = scan_id_name_rows(reader_ds, &[rec_clean]).await;
    assert_eq!(rows_after_flush, rows);
}

// =============================================================================
// 2. Tombstones, deletes & resurrection (zero duplicates)
// =============================================================================

#[tokio::test]
async fn test_read_only_recovery_tombstones_deletes_and_resurrection() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let dataset = create_mem_wal_dataset(
        uri,
        schema.clone(),
        id_name_batch(&schema, &[(1, "v1"), (2, "v2"), (3, "v3")]),
    )
    .await;
    let shard_id = Uuid::new_v4();

    // Flush row 4 into SSTable first.
    {
        let writer = dataset
            .mem_wal_writer_builder(shard_id)
            .with_durable_write(true)
            .with_max_wal_flush_interval(Duration::from_millis(5))
            .open()
            .await
            .unwrap();
        writer
            .put(vec![id_name_batch(&schema, &[(4, "flushed_4")])])
            .await
            .unwrap();
        writer.close().await.unwrap();
    }

    // Now write unflushed durable update, deletes, and resurrection.
    let writer = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .with_max_wal_flush_interval(Duration::from_millis(5))
        .open()
        .await
        .unwrap();
    writer
        .put(vec![id_name_batch(&schema, &[(2, "v2_updated")])])
        .await
        .unwrap();
    writer.delete(vec![id_keys_batch(&[1, 4])]).await.unwrap();
    writer
        .put(vec![id_name_batch(&schema, &[(1, "v1_resurrected")])])
        .await
        .unwrap();

    let reader_ds = Arc::new(Dataset::open(uri).await.unwrap());
    let rec = reader_ds
        .recover_mem_wal_shard_read_only(shard_id, ReadOnlyRecoveryOptions::default())
        .await
        .unwrap()
        .unwrap();
    let rows = scan_id_name_rows(reader_ds, &[rec]).await;
    assert_eq!(
        rows,
        BTreeMap::from([
            (1, "v1_resurrected".to_string()),
            (2, "v2_updated".to_string()),
            (3, "v3".to_string()),
        ])
    );

    writer.close().await.unwrap();
}

// =============================================================================
// 3. Multi-generation + mixed unstamped/stamped dedup
// =============================================================================

#[tokio::test]
async fn test_read_only_recovery_multi_generation_and_mixed_unstamped_stamped() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let dataset =
        create_mem_wal_dataset(uri, schema.clone(), id_name_batch(&schema, &[(1, "base")])).await;
    let shard_id = Uuid::new_v4();

    // Create initial manifest via writer open + close (epoch 1, gen 1, replay_after 0).
    let writer = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .open()
        .await
        .unwrap();
    writer.close().await.unwrap();

    let manifest = ShardManifestStore::new(
        dataset.storage(None).await.unwrap(),
        &dataset.branch_location().path,
        &dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .unwrap()
            .dir_id,
        shard_id,
        16,
    )
    .latest()
    .await
    .unwrap()
    .unwrap();
    let base_gen = manifest.current_generation;
    let epoch = manifest.writer_epoch;
    let pos1 = manifest.replay_after_wal_entry_position + 1;

    // Positions pos1 and pos1 + 1: TWO unstamped prefix entries. With
    // `max_memtable_size = 1`, `pos1` enters an empty memtable and `pos1 + 1`
    // arrives when the active memtable is NON-EMPTY and at flush threshold,
    // exercising `find_next_generation_position_for_read_only` lookahead so
    // `pos1 + 1` stays constrained to `base_gen` rather than rotating early.
    write_raw_wal_entry(
        &dataset,
        shard_id,
        pos1,
        epoch,
        false,
        None,
        &[storage_batch(&[
            (1, "unstamped_1", false),
            (2, "old_2", false),
        ])],
    )
    .await;
    write_raw_wal_entry(
        &dataset,
        shard_id,
        pos1 + 1,
        epoch,
        false,
        None,
        &[storage_batch(&[(4, "unstamped_2", false)])],
    )
    .await;
    // Position pos1 + 2: stamped base_gen.
    write_raw_wal_entry(
        &dataset,
        shard_id,
        pos1 + 2,
        epoch,
        false,
        Some(base_gen),
        &[storage_batch(&[(2, "stamped_gen1", false)])],
    )
    .await;
    // Position pos1 + 3: stamped base_gen + 1 (rotates base_gen into frozen!).
    write_raw_wal_entry(
        &dataset,
        shard_id,
        pos1 + 3,
        epoch,
        false,
        Some(base_gen + 1),
        &[storage_batch(&[
            (2, "stamped_gen2", false),
            (3, "gen2_3", false),
        ])],
    )
    .await;

    let reader_ds = Arc::new(Dataset::open(uri).await.unwrap());
    // Set tiny `max_memtable_size` so pos1 + 1 hits flush threshold on a
    // non-empty memtable and triggers lookahead to keep the unstamped prefix
    // constrained to `base_gen`.
    let opts = ReadOnlyRecoveryOptions::default().with_writer_options(WriterOptions {
        max_memtable_size: Some(1),
        max_memtable_batches: Some(8),
        max_memtable_rows: Some(100),
        ..Default::default()
    });
    let rec = reader_ds
        .recover_mem_wal_shard_read_only(shard_id, opts)
        .await
        .unwrap()
        .unwrap();
    let mem = rec.in_memory.as_ref().unwrap();
    assert_eq!(mem.active.generation, base_gen + 1);
    assert_eq!(mem.frozen.len(), 1);
    assert_eq!(mem.frozen[0].generation, base_gen);
    assert_eq!(
        mem.frozen[0].batch_store.len(),
        3,
        "lookahead must keep both unstamped entries plus stamped base_gen in a single generation"
    );

    let rows = scan_id_name_rows(reader_ds, &[rec]).await;
    assert_eq!(
        rows,
        BTreeMap::from([
            (1, "unstamped_1".to_string()),
            (2, "stamped_gen2".to_string()),
            (3, "gen2_3".to_string()),
            (4, "unstamped_2".to_string()),
        ])
    );

    // Subcase 3b: Concurrent writer takeover (higher-epoch entry) encountered
    // DURING lookahead returns `LookaheadOutcome::CoherenceMismatch`.
    let shard_takeover = Uuid::new_v4();
    let w2 = dataset
        .mem_wal_writer_builder(shard_takeover)
        .with_durable_write(true)
        .open()
        .await
        .unwrap();
    w2.close().await.unwrap();
    let manifest2 = ShardManifestStore::new(
        dataset.storage(None).await.unwrap(),
        &dataset.branch_location().path,
        &dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .unwrap()
            .dir_id,
        shard_takeover,
        16,
    )
    .latest()
    .await
    .unwrap()
    .unwrap();
    let ep2 = manifest2.writer_epoch;
    let p0 = manifest2.replay_after_wal_entry_position + 1;
    // Two unstamped entries at `ep2` so `p0 + 1` enters a non-empty memtable at
    // flush threshold and calls `find_next_generation_position_for_read_only`,
    // which immediately sees `p0 + 2` at `ep2 + 1` (> manifest epoch).
    write_raw_wal_entry(
        &dataset,
        shard_takeover,
        p0,
        ep2,
        false,
        None,
        &[storage_batch(&[(10, "pre_takeover_1", false)])],
    )
    .await;
    write_raw_wal_entry(
        &dataset,
        shard_takeover,
        p0 + 1,
        ep2,
        false,
        None,
        &[storage_batch(&[(11, "pre_takeover_2", false)])],
    )
    .await;
    write_raw_wal_entry(
        &dataset,
        shard_takeover,
        p0 + 2,
        ep2 + 1,
        false,
        Some(manifest2.current_generation),
        &[storage_batch(&[(12, "takeover_entry", false)])],
    )
    .await;

    let reader_ds2 = Arc::new(Dataset::open(uri).await.unwrap());
    let err = reader_ds2
        .recover_mem_wal_shard_read_only(
            shard_takeover,
            ReadOnlyRecoveryOptions::default()
                .with_max_coherence_retries(0)
                .with_writer_options(WriterOptions {
                    max_memtable_size: Some(1),
                    max_memtable_batches: Some(8),
                    max_memtable_rows: Some(100),
                    ..Default::default()
                }),
        )
        .await
        .err()
        .expect("higher-epoch entry observed during lookahead must trigger coherence mismatch");
    assert!(
        matches!(err, Error::IO { .. }) && err.to_string().contains("failed coherence check"),
        "expected coherence exhaustion error from lookahead mismatch, got {err:?}"
    );
}

// =============================================================================
// 4. Unfenced live peer writer
// =============================================================================

#[tokio::test]
async fn test_read_only_recovery_unfenced_live_peer_writer() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let dataset =
        create_mem_wal_dataset(uri, schema.clone(), id_name_batch(&schema, &[(1, "base")])).await;
    let shard_id = Uuid::new_v4();

    let writer = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .with_max_wal_flush_interval(Duration::from_millis(5))
        .open()
        .await
        .unwrap();
    writer
        .put(vec![id_name_batch(&schema, &[(2, "live_a")])])
        .await
        .unwrap();

    // Independent reader recovers read-only while Writer A is still live.
    let reader_ds = Arc::new(Dataset::open(uri).await.unwrap());
    let rec = reader_ds
        .recover_mem_wal_shard_read_only(shard_id, ReadOnlyRecoveryOptions::default())
        .await
        .unwrap()
        .unwrap();
    let rows = scan_id_name_rows(reader_ds.clone(), &[rec]).await;
    assert_eq!(rows.get(&2).map(String::as_str), Some("live_a"));

    // Writer A MUST remain unfenced, accept more durable writes, and close cleanly.
    writer
        .put(vec![id_name_batch(&schema, &[(3, "live_b")])])
        .await
        .unwrap();
    writer.close().await.unwrap();

    let rec_after = reader_ds
        .recover_mem_wal_shard_read_only(shard_id, ReadOnlyRecoveryOptions::default())
        .await
        .unwrap()
        .unwrap();
    assert!(rec_after.in_memory.is_none());
    let rows_after = scan_id_name_rows(reader_ds, &[rec_after]).await;
    assert_eq!(rows_after.get(&3).map(String::as_str), Some("live_b"));
}

// =============================================================================
// 5. Pipelined post-gap orphan & GC'd boundary anchor
// =============================================================================

#[tokio::test]
async fn test_read_only_recovery_pipelined_post_gap_orphan_and_gced_boundary() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let dataset =
        create_mem_wal_dataset(uri, schema.clone(), id_name_batch(&schema, &[(1, "base")])).await;
    let shard_id = Uuid::new_v4();

    // Writer 1 (epoch 1) writes row 10 and flushes (replay_after = 1, gen = 2).
    {
        let w1 = dataset
            .mem_wal_writer_builder(shard_id)
            .with_durable_write(true)
            .with_max_wal_flush_interval(Duration::from_millis(5))
            .open()
            .await
            .unwrap();
        w1.put(vec![id_name_batch(&schema, &[(10, "flushed_10")])])
            .await
            .unwrap();
        w1.close().await.unwrap();
    }
    // Writer 2 (epoch 2) takes over, writes row 20, flushes (replay_after >= 2).
    {
        let w2 = dataset
            .mem_wal_writer_builder(shard_id)
            .with_durable_write(true)
            .with_max_wal_flush_interval(Duration::from_millis(5))
            .open()
            .await
            .unwrap();
        w2.put(vec![id_name_batch(&schema, &[(20, "flushed_20")])])
            .await
            .unwrap();
        w2.close().await.unwrap();
    }

    let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
    let storage = dataset.storage(None).await.unwrap();
    let base_path = dataset.branch_location().path;
    let manifest =
        ShardManifestStore::new(storage.clone(), &base_path, &details.dir_id, shard_id, 16)
            .latest()
            .await
            .unwrap()
            .unwrap();
    let boundary_pos = manifest.replay_after_wal_entry_position;
    let base_gen = manifest.current_generation;
    let epoch2 = manifest.writer_epoch;
    assert!(boundary_pos >= 2);
    assert!(epoch2 >= 2);

    // Put a lower-epoch pipelined orphan at boundary_pos + 1, a valid epoch2 entry at +2,
    // leave a gap at +3, and put an unacknowledged post-gap entry at +4.
    write_raw_wal_entry(
        &dataset,
        shard_id,
        boundary_pos + 1,
        epoch2 - 1,
        true, // pipelined lower-epoch orphan -> MUST be skipped
        Some(base_gen),
        &[storage_batch(&[(999, "orphan", false)])],
    )
    .await;
    write_raw_wal_entry(
        &dataset,
        shard_id,
        boundary_pos + 2,
        epoch2,
        true,
        Some(base_gen),
        &[storage_batch(&[(30, "valid_30", false)])],
    )
    .await;
    write_raw_wal_entry(
        &dataset,
        shard_id,
        boundary_pos + 4, // after gap at +3 -> MUST NOT be read
        epoch2,
        true,
        Some(base_gen),
        &[storage_batch(&[(888, "post_gap", false)])],
    )
    .await;

    // Case A: boundary entry present -> orphan skipped, valid_30 recovered, post_gap ignored.
    let reader_ds = Arc::new(Dataset::open(uri).await.unwrap());
    let rec = reader_ds
        .recover_mem_wal_shard_read_only(shard_id, ReadOnlyRecoveryOptions::default())
        .await
        .unwrap()
        .unwrap();
    let rows = scan_id_name_rows(reader_ds.clone(), &[rec]).await;
    assert!(!rows.contains_key(&999), "pipelined orphan must be skipped");
    assert!(!rows.contains_key(&888), "post-gap entry must not be read");
    assert_eq!(rows.get(&30).map(String::as_str), Some("valid_30"));

    // Case B: GC boundary entry AND all earlier entries -> manifest did NOT advance ->
    // `MissingAnchorWithHigherEntries` MUST fail closed with Error::IO.
    let wal_dir = shard_wal_path(&base_path, &details.dir_id, &shard_id);
    for pos in 1..=boundary_pos {
        let p = wal_dir.clone().join(wal_entry_filename(pos));
        let _ = storage.delete(&p).await;
    }
    let err = reader_ds
        .recover_mem_wal_shard_read_only(shard_id, ReadOnlyRecoveryOptions::default())
        .await
        .err()
        .expect("missing anchor with unchanged manifest must fail closed");
    assert!(
        matches!(err, Error::IO { .. }),
        "expected Error::IO on MissingAnchorWithHigherEntries, got {err:?}"
    );
}

// =============================================================================
// 6. Concurrent flush / takeover coherence retry & exhaustion
// =============================================================================

struct FirstWalReadTrigger {
    fired: AtomicBool,
    writer_to_close: tokio::sync::Mutex<Option<crate::dataset::mem_wal::ShardWriter>>,
}

impl fmt::Debug for FirstWalReadTrigger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FirstWalReadTrigger")
            .field("fired", &self.fired.load(Ordering::Relaxed))
            .finish()
    }
}

#[derive(Debug)]
struct HookStore {
    inner: Arc<dyn StorageBackend>,
    trigger: Arc<FirstWalReadTrigger>,
}

impl fmt::Display for HookStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("read_only_recovery_hook_store")
    }
}

#[async_trait::async_trait]
impl StorageBackend for HookStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> storage::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }
    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: PutMultipartOptions,
    ) -> storage::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }
    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: GetOptions,
    ) -> storage::Result<GetResult> {
        if location.as_ref().contains("/wal/")
            && !self.trigger.fired.swap(true, Ordering::SeqCst)
            && let Some(w) = self.trigger.writer_to_close.lock().await.take()
        {
            w.close().await.unwrap();
        }
        self.inner.get_opts(location, options).await
    }
    fn delete_stream(
        &self,
        locations: BoxStream<'static, storage::Result<ObjectPath>>,
    ) -> BoxStream<'static, storage::Result<ObjectPath>> {
        self.inner.delete_stream(locations)
    }
    fn list(&self, prefix: Option<&ObjectPath>) -> BoxStream<'static, storage::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }
    fn list_with_offset(
        &self,
        prefix: Option<&ObjectPath>,
        offset: &ObjectPath,
    ) -> BoxStream<'static, storage::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }
    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> storage::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> storage::Result<PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }
    async fn get_ranges(
        &self,
        location: &ObjectPath,
        ranges: &[std::ops::Range<u64>],
    ) -> storage::Result<Vec<bytes::Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }
    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        opts: CopyOptions,
    ) -> storage::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
    async fn rename_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        opts: RenameOptions,
    ) -> storage::Result<()> {
        self.inner.rename_opts(from, to, opts).await
    }
}

#[derive(Debug)]
struct HookWrapper(Arc<FirstWalReadTrigger>);

impl BackendWrapper for HookWrapper {
    fn wrap(&self, _prefix: &str, inner: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(HookStore {
            inner,
            trigger: self.0.clone(),
        })
    }
}

#[tokio::test]
async fn test_read_only_recovery_coherence_retry_and_exhaustion() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let dataset =
        create_mem_wal_dataset(uri, schema.clone(), id_name_batch(&schema, &[(1, "base")])).await;
    let shard_id = Uuid::new_v4();

    // Writer 1 writes row 2 durably without flushing.
    let writer = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .with_max_wal_flush_interval(Duration::from_millis(5))
        .open()
        .await
        .unwrap();
    writer
        .put(vec![id_name_batch(&schema, &[(2, "row_2")])])
        .await
        .unwrap();

    // Trigger a concurrent writer close (manifest flush + advancement) on the
    // FIRST WAL read during attempt 1, proving attempt 1 detects coherence
    // mismatch (post-replay manifest_2 check), releases its BudgetLease, and
    // attempt 2 succeeds cleanly!
    let trigger = Arc::new(FirstWalReadTrigger {
        fired: AtomicBool::new(false),
        writer_to_close: tokio::sync::Mutex::new(Some(writer)),
    });

    let read_params = ReadParams {
        store_params: Some(StorageParams {
            backend_wrappers: vec![Arc::new(HookWrapper(trigger.clone()))],
            ..Default::default()
        }),
        ..Default::default()
    };
    let hooked_ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(read_params)
            .load()
            .await
            .unwrap(),
    );
    let rec = hooked_ds
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default().with_max_coherence_retries(3),
        )
        .await
        .unwrap()
        .expect("retry must converge cleanly");
    assert!(trigger.fired.load(Ordering::SeqCst));
    assert!(
        rec.in_memory.is_none(),
        "second attempt sees flushed manifest"
    );
    let rows = scan_id_name_rows(hooked_ds, &[rec]).await;
    assert_eq!(rows.get(&2).map(String::as_str), Some("row_2"));

    // Exhaustion: place a higher-epoch WAL entry while manifest stays at lower epoch
    // and set max_coherence_retries = 0 -> must fail closed with Error::IO.
    let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
    let storage = dataset.storage(None).await.unwrap();
    let manifest = ShardManifestStore::new(
        storage,
        &dataset.branch_location().path,
        &details.dir_id,
        shard_id,
        16,
    )
    .latest()
    .await
    .unwrap()
    .unwrap();
    write_raw_wal_entry(
        &dataset,
        shard_id,
        manifest.replay_after_wal_entry_position + 1,
        manifest.writer_epoch + 10,
        false,
        Some(manifest.current_generation),
        &[storage_batch(&[(99, "future_epoch", false)])],
    )
    .await;
    let err = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default().with_max_coherence_retries(0),
        )
        .await
        .err()
        .expect("coherence retry exhaustion must fail closed");
    assert!(matches!(err, Error::IO { .. }), "got {err:?}");
}

// =============================================================================
// 7. Cooperative memory ceiling, zero-budget, invalid options, post-normalization,
//    exact saturation, counterexamples, complete-attempt drop-before-unlock,
//    slot-inclusive accounting, FTS background_maintenance=false, and cancellation
// =============================================================================

type CreateEnterHook = Arc<dyn Fn(usize) + Send + Sync>;
type InsertEnterHook = Arc<dyn Fn(usize, &RecordBatch) + Send + Sync>;

struct CountingPlugin {
    create_calls: Arc<AtomicUsize>,
    insert_calls: Arc<AtomicUsize>,
    live_instances: Arc<AtomicUsize>,
    reported_create_bytes: usize,
    reported_insert_bytes: usize,
    fail_insert_on_call: Option<usize>,
    on_create_enter: Option<CreateEnterHook>,
    on_insert_enter: Option<InsertEnterHook>,
}

impl fmt::Debug for CountingPlugin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CountingPlugin").finish()
    }
}

struct CountingIndex {
    columns: Vec<String>,
    insert_calls: Arc<AtomicUsize>,
    live_instances: Arc<AtomicUsize>,
    reported_bytes: AtomicUsize,
    reported_insert_bytes: usize,
    fail_insert_on_call: Option<usize>,
    on_insert_enter: Option<InsertEnterHook>,
}

impl fmt::Debug for CountingIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CountingIndex").finish()
    }
}

impl Drop for CountingIndex {
    fn drop(&mut self) {
        self.live_instances.fetch_sub(1, Ordering::SeqCst);
    }
}

#[lance_derive::async_trait]
impl MemIndex for CountingIndex {
    fn columns(&self) -> &[String] {
        &self.columns
    }
    fn can_answer(&self, _query: &dyn MemQuery) -> bool {
        false
    }
    fn insert(&self, batch: &RecordBatch, _row_offset: RowPosition) -> Result<()> {
        let call = self.insert_calls.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some(hook) = &self.on_insert_enter {
            hook(call, batch);
        }
        if self.fail_insert_on_call == Some(call) {
            return Err(Error::internal("injected plugin insert failure"));
        }
        self.reported_bytes
            .fetch_add(self.reported_insert_bytes, Ordering::SeqCst);
        Ok(())
    }
    fn resident_bytes(&self) -> usize {
        self.reported_bytes.load(Ordering::SeqCst)
    }
    fn search(&self, _query: &dyn MemQuery, _ctx: &SearchContext) -> Result<Option<MemMatches>> {
        Ok(None)
    }
    async fn flush(&self, _ctx: &FlushContext<'_>) -> Result<FlushOutcome> {
        Ok(FlushOutcome::Skip)
    }
}

#[lance_derive::async_trait]
impl MemIndexPlugin for CountingPlugin {
    fn name(&self) -> &str {
        "CountingTestPlugin"
    }
    fn details_message(&self) -> &str {
        "BTreeIndexDetails"
    }
    fn flush_index_type(&self) -> IndexType {
        IndexType::BTree
    }
    fn training_criteria(&self) -> TrainingCriteria {
        TrainingCriteria::new(TrainingOrdering::None)
    }
    async fn resolve(&self, ctx: &ResolveContext<'_>) -> Result<ResolvedIndex> {
        Ok(ResolvedIndex::plain(ctx.columns.to_vec()))
    }
    fn validate(&self, ctx: &MemIndexBuildContext<'_>) -> Result<()> {
        ctx.check_top_level_columns()
    }
    fn create(&self, ctx: &MemIndexBuildContext<'_>) -> Result<Arc<dyn MemIndex>> {
        let call = self.create_calls.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some(hook) = &self.on_create_enter {
            hook(call);
        }
        self.live_instances.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(CountingIndex {
            columns: ctx.columns.to_vec(),
            insert_calls: self.insert_calls.clone(),
            live_instances: self.live_instances.clone(),
            reported_bytes: AtomicUsize::new(self.reported_create_bytes),
            reported_insert_bytes: self.reported_insert_bytes,
            fail_insert_on_call: self.fail_insert_on_call,
            on_insert_enter: self.on_insert_enter.clone(),
        }))
    }
}

#[tokio::test]
async fn test_read_only_recovery_zero_budget_and_invalid_options() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(id_name_batch(&schema, &[(1, "a")]))], schema.clone()),
        uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["name"],
            IndexType::BTree,
            Some("name_btree".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    let shard_id = Uuid::new_v4();

    // Cleanly flushed shard succeeds with max_resident_bytes == Some(0).
    {
        let w = dataset
            .mem_wal_writer_builder(shard_id)
            .with_durable_write(true)
            .with_max_wal_flush_interval(Duration::from_millis(5))
            .open()
            .await
            .unwrap();
        w.put(vec![id_name_batch(&schema, &[(2, "flushed")])])
            .await
            .unwrap();
        w.close().await.unwrap();
    }
    let clean = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default().with_max_resident_bytes(0),
        )
        .await
        .unwrap()
        .unwrap();
    assert!(clean.in_memory.is_none());
    assert_eq!(clean.resident_bytes(), 0);

    // Dirty shard with max_resident_bytes == Some(0) fails BEFORE creating any plugin.
    let writer = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .with_max_wal_flush_interval(Duration::from_millis(5))
        .open()
        .await
        .unwrap();
    writer
        .put(vec![id_name_batch(&schema, &[(3, "dirty")])])
        .await
        .unwrap();

    let create_calls = Arc::new(AtomicUsize::new(0));
    let insert_calls = Arc::new(AtomicUsize::new(0));
    let live_instances = Arc::new(AtomicUsize::new(0));
    let mut registry = MemIndexRegistry::default();
    registry
        .replace_plugin(Arc::new(CountingPlugin {
            create_calls: create_calls.clone(),
            insert_calls: insert_calls.clone(),
            live_instances: live_instances.clone(),
            reported_create_bytes: 0,
            reported_insert_bytes: 0,
            fail_insert_on_call: None,
            on_create_enter: None,
            on_insert_enter: None,
        }))
        .unwrap();

    let err = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_max_resident_bytes(0)
                .with_mem_index_registry(registry),
        )
        .await
        .err()
        .expect("dirty shard must fail with 0 budget");
    assert!(matches!(err, Error::Execution { .. }), "got {err:?}");
    assert_eq!(create_calls.load(Ordering::SeqCst), 0);
    assert_eq!(insert_calls.load(Ordering::SeqCst), 0);
    assert_eq!(live_instances.load(Ordering::SeqCst), 0);

    // Invalid WriterOptions must return InvalidInput, never panic.
    for bad in [
        WriterOptions {
            max_memtable_batches: Some(0),
            ..Default::default()
        },
        WriterOptions {
            max_memtable_rows: Some(0),
            ..Default::default()
        },
        WriterOptions {
            max_unflushed_memtable_bytes: Some(0),
            ..Default::default()
        },
    ] {
        let err = dataset
            .recover_mem_wal_shard_read_only(
                shard_id,
                ReadOnlyRecoveryOptions::default().with_writer_options(bad),
            )
            .await
            .err()
            .expect("invalid writer options must return InvalidInput");
        assert!(matches!(err, Error::InvalidInput { .. }), "got {err:?}");
    }

    writer.close().await.unwrap();
}

#[tokio::test]
async fn test_read_only_recovery_post_normalization_admission() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();

    let mut id_meta = HashMap::new();
    id_meta.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    let struct_fields: arrow_schema::Fields = vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Int32, true),
        Field::new("c", DataType::Int32, true),
        Field::new("d", DataType::Int32, true),
    ]
    .into();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false).with_metadata(id_meta),
        Field::new("meta", DataType::Struct(struct_fields.clone()), true),
    ]));

    let init_struct = StructArray::try_new(
        struct_fields.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(Int32Array::from(vec![2])),
            Arc::new(Int32Array::from(vec![3])),
            Arc::new(Int32Array::from(vec![4])),
        ],
        None,
    )
    .unwrap();
    let init_batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from(vec![1])), Arc::new(init_struct)],
    )
    .unwrap();
    let dataset = create_mem_wal_dataset(uri, schema.clone(), init_batch).await;
    let shard_id = Uuid::new_v4();

    // Create initial manifest cleanly.
    let w = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .open()
        .await
        .unwrap();
    w.close().await.unwrap();

    // Craft a raw WAL batch whose nullable Struct column has 65,536 null rows
    // while its 4 child arrays have NO null buffers (`None`). When
    // `normalize_batches` runs `push_struct_nulls_down`, each child array gains a
    // freshly allocated 8 KiB null bitmap (~32 KiB total growth).
    let n = 65_536usize;
    let raw_struct = StructArray::try_new(
        struct_fields.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0i32; n])),
            Arc::new(Int32Array::from(vec![0i32; n])),
            Arc::new(Int32Array::from(vec![0i32; n])),
            Arc::new(Int32Array::from(vec![0i32; n])),
        ],
        Some(arrow_buffer::NullBuffer::new_null(n)),
    )
    .unwrap();
    let storage_schema = Arc::new(ArrowSchema::new(vec![
        schema.field(0).clone(),
        schema.field(1).clone(),
        Field::new("_tombstone", DataType::Boolean, false),
    ]));
    let raw_batch = RecordBatch::try_new(
        storage_schema,
        vec![
            Arc::new(Int64Array::from_iter_values(2..(2 + n as i64))),
            Arc::new(raw_struct),
            Arc::new(arrow_array::BooleanArray::from(vec![false; n])),
        ],
    )
    .unwrap();
    let raw_bytes = BatchStore::estimate_batches_retained_bytes(std::slice::from_ref(&raw_batch));

    write_raw_wal_entry(&dataset, shard_id, 1, 1, false, Some(1), &[raw_batch]).await;

    // First recover with ample budget to measure exact post-normalization accounted bytes.
    let writer_opts = WriterOptions {
        max_memtable_batches: Some(16),
        max_memtable_rows: Some(n * 2),
        ..Default::default()
    };
    let full = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default().with_writer_options(writer_opts.clone()),
        )
        .await
        .unwrap()
        .unwrap();
    let floor = pk_bloom_filter_bytes() + BatchStore::slots_bytes(16);
    let post_norm_total = full.resident_bytes();
    assert!(
        post_norm_total > floor + raw_bytes,
        "push_struct_nulls_down must strictly increase retained bytes (post={post_norm_total}, floor+raw={})",
        floor + raw_bytes
    );

    // Budget strictly between `floor + raw_bytes` and `post_norm_total`:
    // pre-normalization admission would wrongly ADMIT; post-normalization
    // admission MUST REJECT!
    let pre_norm_budget = floor + raw_bytes;
    let err = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_max_resident_bytes(pre_norm_budget)
                .with_writer_options(writer_opts.clone()),
        )
        .await
        .err()
        .expect("budget below post-normalization retained bytes must fail closed");
    assert!(matches!(err, Error::Execution { .. }), "got {err:?}");

    // Exact `post_norm_total` budget MUST succeed!
    let exact = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_max_resident_bytes(post_norm_total)
                .with_writer_options(writer_opts),
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(exact.resident_bytes(), post_norm_total);
}

#[tokio::test]
async fn test_read_only_recovery_exact_saturation_precheck_skips_insert_batches() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(id_name_batch(&schema, &[(1, "base")]))], schema.clone()),
        uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["name"],
            IndexType::BTree,
            Some("name_btree".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    let shard_id = Uuid::new_v4();

    let writer = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .with_max_wal_flush_interval(Duration::from_millis(5))
        .open()
        .await
        .unwrap();
    writer
        .put(vec![id_name_batch(&schema, &[(2, "exact_fit")])])
        .await
        .unwrap();

    // First recover with ample budget to measure the exact non-index accounted bytes.
    let probe = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default().with_writer_options(WriterOptions {
                max_memtable_batches: Some(16),
                ..Default::default()
            }),
        )
        .await
        .unwrap()
        .unwrap();
    let active = &probe.in_memory.as_ref().unwrap().active;
    let exact_non_index_bytes = BatchStore::slots_bytes(active.batch_store.capacity())
        + active.batch_store.retained_bytes()
        + pk_bloom_filter_bytes();

    // Now set limit == exact_non_index_bytes so after BatchStore append, remaining == 0.
    // The counting plugin MUST observe 0 insert calls!
    let create_calls = Arc::new(AtomicUsize::new(0));
    let insert_calls = Arc::new(AtomicUsize::new(0));
    let live_instances = Arc::new(AtomicUsize::new(0));
    let mut registry = MemIndexRegistry::default();
    registry
        .replace_plugin(Arc::new(CountingPlugin {
            create_calls: create_calls.clone(),
            insert_calls: insert_calls.clone(),
            live_instances: live_instances.clone(),
            reported_create_bytes: 0,
            reported_insert_bytes: 0,
            fail_insert_on_call: None,
            on_create_enter: None,
            on_insert_enter: None,
        }))
        .unwrap();

    let err = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_max_resident_bytes(exact_non_index_bytes)
                .with_mem_index_registry(registry)
                .with_writer_options(WriterOptions {
                    max_memtable_batches: Some(16),
                    ..Default::default()
                }),
        )
        .await
        .err()
        .expect("exact saturation before indexing must fail closed");
    assert!(matches!(err, Error::Execution { .. }), "got {err:?}");
    assert_eq!(
        insert_calls.load(Ordering::SeqCst),
        0,
        "indexes.insert_batches must NOT be invoked when remaining == 0"
    );
    assert_eq!(live_instances.load(Ordering::SeqCst), 0);

    writer.close().await.unwrap();
}

#[tokio::test]
async fn test_read_only_recovery_memory_ceiling_counterexamples() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let vector_dim = 8;
    let schema = create_test_schema(vector_dim);
    let init = create_test_batch(&schema, 0, 20, vector_dim);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(init)], schema.clone()),
        uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_string()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::with_ivf_pq_params(
                MetricType::L2,
                IvfBuildParams::new(2),
                PQBuildParams::new(2, 8),
            ),
            true,
        )
        .await
        .unwrap();
    dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    let shard_id = Uuid::new_v4();

    // 1. Write batches triggering SupersededLog (repeated PK), BTree growth,
    //    FTS 1000 distinct terms, and HNSW upfront + dynamic growth.
    let writer = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .with_max_wal_flush_interval(Duration::from_millis(5))
        .with_max_memtable_rows(2048)
        .open()
        .await
        .unwrap();
    let many_terms: String = (0..1000)
        .map(|i| format!("t{i:04}"))
        .collect::<Vec<_>>()
        .join(" ");
    let fts_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![100, 100])), // repeated PK -> SupersededLog!
            Arc::new(
                FixedSizeListArray::try_new_from_values(
                    Float32Array::from(vec![0.5_f32; 2 * vector_dim as usize]),
                    vector_dim,
                )
                .unwrap(),
            ),
            Arc::new(StringArray::from(vec![many_terms.as_str(), "override"])),
        ],
    )
    .unwrap();
    writer.put(vec![fts_batch]).await.unwrap();
    // Additional batch growing BTree arena chunks & HNSW neighbors.
    writer
        .put(vec![create_test_batch(&schema, 200, 200, vector_dim)])
        .await
        .unwrap();

    // Probe full accounted bytes with ample budget.
    let writer_opts = WriterOptions {
        max_memtable_batches: Some(16),
        max_memtable_rows: Some(2048),
        ..Default::default()
    };
    let full = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default().with_writer_options(writer_opts.clone()),
        )
        .await
        .unwrap()
        .unwrap();
    let full_bytes = full.resident_bytes();
    assert!(full_bytes > pk_bloom_filter_bytes() + BatchStore::slots_bytes(16));

    // Tight budget 1 byte below full accounted bytes MUST reject cleanly and leave
    // SharedMemoryBudget reserved == 0!
    let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
    let mut cfg = ShardWriterConfig::default();
    cfg.apply_table_defaults(&details.writer_config_defaults, false)
        .unwrap();
    cfg = writer_opts.clone().resolve(cfg);
    let tight_budget = RecoveryBudgetController::new(Some(full_bytes - 1), None);
    let schema_cell = tokio::sync::OnceCell::new();
    let err = recover_shard_read_only(
        &dataset,
        &details,
        dataset.storage(None).await.unwrap(),
        dataset.branch_location().path,
        shard_id,
        &cfg,
        ReadOnlyIndexMode::Maintained,
        0,
        tight_budget.clone(),
        &schema_cell,
    )
    .await
    .err()
    .expect("tight budget below actual accounted bytes must reject");
    assert!(matches!(err, Error::Execution { .. }), "got {err:?}");
    assert_eq!(tight_budget.reserved(), 0, "budget lease must not leak");

    // HNSW upfront reservation rejected before first insert: set limit above
    // memtable shell pre_floor but below HNSW upfront reserved_bytes.
    let pre_floor = pk_bloom_filter_bytes() + BatchStore::slots_bytes(16);
    let upfront_budget = RecoveryBudgetController::new(Some(pre_floor + 1024), None);
    let err_upfront = recover_shard_read_only(
        &dataset,
        &details,
        dataset.storage(None).await.unwrap(),
        dataset.branch_location().path,
        shard_id,
        &cfg,
        ReadOnlyIndexMode::Maintained,
        0,
        upfront_budget.clone(),
        &schema_cell,
    )
    .await
    .err()
    .expect("HNSW upfront reservation must be rejected before row indexing");
    assert!(matches!(err_upfront, Error::Execution { .. }));
    assert_eq!(upfront_budget.reserved(), 0);

    // Exact budget == full_bytes succeeds and satisfies resident_bytes() <= limit.
    let exact_ok = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_max_resident_bytes(full_bytes)
                .with_writer_options(writer_opts),
        )
        .await
        .unwrap()
        .unwrap();
    assert!(exact_ok.resident_bytes() <= full_bytes);

    writer.close().await.unwrap();
}

#[tokio::test]
async fn test_read_only_recovery_complete_attempt_drop_before_unlock_and_cancel_with_frozen() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(id_name_batch(&schema, &[(1, "base")]))], schema.clone()),
        uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["name"],
            IndexType::BTree,
            Some("name_btree".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();

    // Seed two shards (A and B) both with 2 unflushed generations (gen 1 frozen + gen 2 active).
    let shard_a = Uuid::new_v4();
    let shard_b = Uuid::new_v4();
    for shard_id in [shard_a, shard_b] {
        let w = dataset
            .mem_wal_writer_builder(shard_id)
            .with_durable_write(true)
            .open()
            .await
            .unwrap();
        w.close().await.unwrap();
        write_raw_wal_entry(
            &dataset,
            shard_id,
            1,
            1,
            false,
            Some(1),
            &[storage_batch(&[(10, "gen1", false)])],
        )
        .await;
        write_raw_wal_entry(
            &dataset,
            shard_id,
            2,
            1,
            false,
            Some(2),
            &[storage_batch(&[(20, "gen2", false)])],
        )
        .await;
    }

    let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
    let storage = dataset.storage(None).await.unwrap();
    let base_path = dataset.branch_location().path;

    // --- Subtest A: Overshoot on gen 2 while gen 1 is frozen destroys BOTH
    //     gen 1 (frozen) AND gen 2 (active) inside spawn_blocking BEFORE
    //     unlocking index_gate / returning lease bytes (even while the failed
    //     async task has not resumed)!
    let live_instances = Arc::new(AtomicUsize::new(0));
    let insert_calls = Arc::new(AtomicUsize::new(0));
    let overshoot_bytes = 256 * 1024;
    let mut registry = MemIndexRegistry::default();
    registry
        .replace_plugin(Arc::new(CountingPlugin {
            create_calls: Arc::new(AtomicUsize::new(0)),
            insert_calls: insert_calls.clone(),
            live_instances: live_instances.clone(),
            reported_create_bytes: 0,
            reported_insert_bytes: overshoot_bytes,
            fail_insert_on_call: None,
            on_create_enter: None,
            on_insert_enter: None,
        }))
        .unwrap();

    // Limit allows gen 1 (1 * overshoot_bytes + 1 shell) + gen 2 shell, but
    // gen 2 insert pushes total to 2 * overshoot_bytes > limit!
    let shell_floor = pk_bloom_filter_bytes() + BatchStore::slots_bytes(8);
    let limit = shell_floor * 2 + overshoot_bytes + 64 * 1024;
    let budget = RecoveryBudgetController::new(Some(limit), None);
    let mut cfg = ShardWriterConfig::new_with_registry(Uuid::nil(), registry.clone());
    cfg.max_memtable_batches = 8;
    let schema_cell = tokio::sync::OnceCell::new();

    let err = recover_shard_read_only(
        &dataset,
        &details,
        storage.clone(),
        base_path.clone(),
        shard_a,
        &cfg,
        ReadOnlyIndexMode::Maintained,
        0,
        budget.clone(),
        &schema_cell,
    )
    .await
    .err()
    .expect("gen 2 overshoot must fail closed");
    assert!(matches!(err, Error::Execution { .. }));
    assert_eq!(live_instances.load(Ordering::SeqCst), 0);
    assert_eq!(budget.reserved(), 0);

    // --- Subtest B: Insertion error on gen 2 while gen 1 is frozen destroys BOTH
    //     generations before unlocking index_gate and releasing budget!
    let live_b = Arc::new(AtomicUsize::new(0));
    let insert_b = Arc::new(AtomicUsize::new(0));
    let mut reg_err = MemIndexRegistry::default();
    reg_err
        .replace_plugin(Arc::new(CountingPlugin {
            create_calls: Arc::new(AtomicUsize::new(0)),
            insert_calls: insert_b.clone(),
            live_instances: live_b.clone(),
            reported_create_bytes: 0,
            reported_insert_bytes: 1024,
            fail_insert_on_call: Some(2), // fail on gen 2 while gen 1 is frozen!
            on_create_enter: None,
            on_insert_enter: None,
        }))
        .unwrap();
    let budget_b = RecoveryBudgetController::new(Some(16 * 1024 * 1024), None);
    let mut cfg_b = ShardWriterConfig::new_with_registry(Uuid::nil(), reg_err);
    cfg_b.max_memtable_batches = 8;
    let cell_b = tokio::sync::OnceCell::new();
    let err_b = recover_shard_read_only(
        &dataset,
        &details,
        storage.clone(),
        base_path.clone(),
        shard_a,
        &cfg_b,
        ReadOnlyIndexMode::Maintained,
        0,
        budget_b.clone(),
        &cell_b,
    )
    .await
    .err()
    .expect("gen 2 insert error must propagate");
    assert!(matches!(err_b, Error::Internal { .. }));
    assert_eq!(live_b.load(Ordering::SeqCst), 0);
    assert_eq!(budget_b.reserved(), 0);

    // --- Subtest C: Cancellation mid-insert_batches with frozen generation +
    //     waiting sibling shard!
    //     Shard A blocks inside gen 2 insert (holding `index_gate`, with gen 1
    //     frozen + gen 2 active + `stored` batches). Waiting sibling Shard B
    //     queues behind `index_gate`. We abort Shard A, then release its insert
    //     barrier so `insert_batches` and `sync_to` both succeed within budget;
    //     the post-`sync_to` cancellation recheck MUST destroy `stored`,
    //     `indexes`, `active`, `frozen`, and `lease` BEFORE unlocking
    //     `index_gate`. At the exact instant Shard B acquires `index_gate`,
    //     both Shard A's index instances AND its retained Arrow batch Arrays
    //     (Weak<dyn Array>) MUST already be dead!
    let live_c = Arc::new(AtomicUsize::new(0));
    let entered_gen2 = Arc::new(Notify::new());
    let release_gen2 = Arc::new(std::sync::Mutex::new(false));
    let release_cv = Arc::new(std::sync::Condvar::new());
    let a_batch_weaks: Arc<std::sync::Mutex<Vec<std::sync::Weak<dyn arrow_array::Array>>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let obs_live_at_b_create = Arc::new(AtomicUsize::new(usize::MAX));
    let obs_weaks_at_b_create = Arc::new(AtomicUsize::new(usize::MAX));
    let obs_reserved_at_b_create = Arc::new(AtomicUsize::new(usize::MAX));
    let obs_live_at_b_insert = Arc::new(AtomicUsize::new(usize::MAX));
    let obs_weaks_at_b_insert = Arc::new(AtomicUsize::new(usize::MAX));

    let budget_c = RecoveryBudgetController::new(Some(16 * 1024 * 1024), None);
    let entered_hook = entered_gen2.clone();
    let rel_hook = release_gen2.clone();
    let cv_hook = release_cv.clone();
    let weaks_insert_hook = a_batch_weaks.clone();
    let live_insert_hook = live_c.clone();
    let obs_live_insert_hook = obs_live_at_b_insert.clone();
    let obs_weaks_insert_hook = obs_weaks_at_b_insert.clone();

    let weaks_create_hook = a_batch_weaks.clone();
    let live_create_hook = live_c.clone();
    let budget_create_hook = budget_c.clone();
    let obs_live_create_hook = obs_live_at_b_create.clone();
    let obs_weaks_create_hook = obs_weaks_at_b_create.clone();
    let obs_reserved_create_hook = obs_reserved_at_b_create.clone();

    let mut reg_c = MemIndexRegistry::default();
    reg_c
        .replace_plugin(Arc::new(CountingPlugin {
            create_calls: Arc::new(AtomicUsize::new(0)),
            insert_calls: Arc::new(AtomicUsize::new(0)),
            live_instances: live_c.clone(),
            reported_create_bytes: 0,
            reported_insert_bytes: 1024,
            fail_insert_on_call: None,
            on_create_enter: Some(Arc::new(move |call| {
                if call == 3 {
                    // Shard B just acquired `index_gate` for its first index!
                    // Shard A's gen 1 (frozen), gen 2 (active), stored batches,
                    // and lease MUST already be completely destroyed.
                    let alive_weaks = weaks_create_hook
                        .lock()
                        .unwrap()
                        .iter()
                        .filter(|w| w.upgrade().is_some())
                        .count();
                    obs_live_create_hook
                        .store(live_create_hook.load(Ordering::SeqCst), Ordering::SeqCst);
                    obs_weaks_create_hook.store(alive_weaks, Ordering::SeqCst);
                    obs_reserved_create_hook.store(budget_create_hook.reserved(), Ordering::SeqCst);
                }
            })),
            on_insert_enter: Some(Arc::new(move |call, batch| {
                if call <= 2 {
                    weaks_insert_hook
                        .lock()
                        .unwrap()
                        .push(Arc::downgrade(batch.column(0)));
                }
                if call == 2 {
                    entered_hook.notify_one();
                    let mut guard = rel_hook.lock().unwrap();
                    while !*guard {
                        guard = cv_hook.wait(guard).unwrap();
                    }
                } else if call == 3 {
                    let alive_weaks = weaks_insert_hook
                        .lock()
                        .unwrap()
                        .iter()
                        .filter(|w| w.upgrade().is_some())
                        .count();
                    obs_live_insert_hook
                        .store(live_insert_hook.load(Ordering::SeqCst), Ordering::SeqCst);
                    obs_weaks_insert_hook.store(alive_weaks, Ordering::SeqCst);
                }
            })),
        }))
        .unwrap();
    let mut cfg_c = ShardWriterConfig::new_with_registry(Uuid::nil(), reg_c);
    cfg_c.max_memtable_batches = 8;
    let ds_c = dataset.clone();
    let details_c = details.clone();
    let storage_c = storage.clone();
    let base_c = base_path.clone();
    let cfg_c_a = cfg_c.clone();
    let budget_c_a = budget_c.clone();

    let task_a = tokio::spawn(async move {
        let cell = tokio::sync::OnceCell::new();
        recover_shard_read_only(
            &ds_c,
            &details_c,
            storage_c,
            base_c,
            shard_a,
            &cfg_c_a,
            ReadOnlyIndexMode::Maintained,
            0,
            budget_c_a,
            &cell,
        )
        .await
    });

    // Wait until Shard A is inside gen 2's insert (with gen 1 frozen!).
    entered_gen2.notified().await;
    assert_eq!(
        live_c.load(Ordering::SeqCst),
        2,
        "gen 1 (frozen) + gen 2 (active) must both be live before cancel"
    );
    assert_eq!(
        a_batch_weaks.lock().unwrap().len(),
        2,
        "both gen 1 and gen 2 batch arrays must be tracked"
    );

    // Spawn waiting sibling Shard B while Shard A holds `index_gate`.
    let ds_b = dataset.clone();
    let details_b = details.clone();
    let storage_b = storage.clone();
    let base_b = base_path.clone();
    let cfg_c_b = cfg_c.clone();
    let budget_c_b = budget_c.clone();
    let task_b = tokio::spawn(async move {
        let cell = tokio::sync::OnceCell::new();
        recover_shard_read_only(
            &ds_b,
            &details_b,
            storage_b,
            base_b,
            shard_b,
            &cfg_c_b,
            ReadOnlyIndexMode::Maintained,
            0,
            budget_c_b,
            &cell,
        )
        .await
    });

    // Give Shard B time to reserve its pre_floor and queue on `index_gate`.
    tokio::time::sleep(Duration::from_millis(50)).await;
    let pre_cancel_reserved = budget_c.reserved();

    // Cancel Shard A's async future while spawn_blocking is still inside insert().
    task_a.abort();
    let _ = task_a.await;

    // Release Shard A's blocking worker -> insert_batches & sync_to succeed, then
    // post-sync_to cancel check MUST destroy stored + indexes + active + frozen
    // + lease BEFORE unlocking `index_gate` for Shard B!
    {
        let mut guard = release_gen2.lock().unwrap();
        *guard = true;
        release_cv.notify_all();
    }

    let (rec_b, lease_b) = task_b
        .await
        .unwrap()
        .unwrap()
        .expect("sibling Shard B must recover cleanly after Shard A cancels");
    assert_eq!(
        obs_live_at_b_create.load(Ordering::SeqCst),
        0,
        "Shard A's frozen + active indexes must be dropped BEFORE unlocking index_gate for Shard B"
    );
    assert_eq!(
        obs_weaks_at_b_create.load(Ordering::SeqCst),
        0,
        "Shard A's retained Arrow batch ownership (stored + active + frozen) must be dropped BEFORE unlocking index_gate"
    );
    assert!(
        obs_reserved_at_b_create.load(Ordering::SeqCst) < pre_cancel_reserved,
        "Shard A's lease must be released BEFORE unlocking index_gate (obs={} pre_cancel={})",
        obs_reserved_at_b_create.load(Ordering::SeqCst),
        pre_cancel_reserved
    );
    assert_eq!(
        obs_live_at_b_insert.load(Ordering::SeqCst),
        1,
        "only Shard B's own index may be live when Shard B enters insert"
    );
    assert_eq!(obs_weaks_at_b_insert.load(Ordering::SeqCst), 0);
    drop(rec_b);
    drop(lease_b);
    assert_eq!(live_c.load(Ordering::SeqCst), 0);
    assert_eq!(budget_c.reserved(), 0);

    // --- Subtest D: Cancellation mid-index-construction (`create_read_only_memtable`)
    //     with frozen gen 1 + waiting sibling Shard B!
    let live_d = Arc::new(AtomicUsize::new(0));
    let entered_create_gen2 = Arc::new(Notify::new());
    let release_create_gen2 = Arc::new(std::sync::Mutex::new(false));
    let release_create_cv = Arc::new(std::sync::Condvar::new());
    let d_batch_weaks: Arc<std::sync::Mutex<Vec<std::sync::Weak<dyn arrow_array::Array>>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let obs_live_d = Arc::new(AtomicUsize::new(usize::MAX));
    let obs_weaks_d = Arc::new(AtomicUsize::new(usize::MAX));

    let entered_d_hook = entered_create_gen2.clone();
    let rel_d_hook = release_create_gen2.clone();
    let cv_d_hook = release_create_cv.clone();
    let weaks_d_create_hook = d_batch_weaks.clone();
    let live_d_create_hook = live_d.clone();
    let obs_live_d_hook = obs_live_d.clone();
    let obs_weaks_d_hook = obs_weaks_d.clone();
    let weaks_d_insert_hook = d_batch_weaks.clone();

    let mut reg_d = MemIndexRegistry::default();
    reg_d
        .replace_plugin(Arc::new(CountingPlugin {
            create_calls: Arc::new(AtomicUsize::new(0)),
            insert_calls: Arc::new(AtomicUsize::new(0)),
            live_instances: live_d.clone(),
            reported_create_bytes: 512,
            reported_insert_bytes: 512,
            fail_insert_on_call: None,
            on_create_enter: Some(Arc::new(move |call| {
                if call == 2 {
                    // Shard A is constructing gen 2's index while gen 1 is frozen.
                    entered_d_hook.notify_one();
                    let mut guard = rel_d_hook.lock().unwrap();
                    while !*guard {
                        guard = cv_d_hook.wait(guard).unwrap();
                    }
                } else if call == 3 {
                    // Shard B acquired `index_gate` immediately after Shard A cancelled.
                    let alive_weaks = weaks_d_create_hook
                        .lock()
                        .unwrap()
                        .iter()
                        .filter(|w| w.upgrade().is_some())
                        .count();
                    obs_live_d_hook
                        .store(live_d_create_hook.load(Ordering::SeqCst), Ordering::SeqCst);
                    obs_weaks_d_hook.store(alive_weaks, Ordering::SeqCst);
                }
            })),
            on_insert_enter: Some(Arc::new(move |call, batch| {
                if call == 1 {
                    weaks_d_insert_hook
                        .lock()
                        .unwrap()
                        .push(Arc::downgrade(batch.column(0)));
                }
            })),
        }))
        .unwrap();
    let budget_d = RecoveryBudgetController::new(Some(16 * 1024 * 1024), None);
    let mut cfg_d = ShardWriterConfig::new_with_registry(Uuid::nil(), reg_d);
    cfg_d.max_memtable_batches = 8;

    let ds_da = dataset.clone();
    let details_da = details.clone();
    let storage_da = storage.clone();
    let base_da = base_path.clone();
    let cfg_da = cfg_d.clone();
    let budget_da = budget_d.clone();
    let task_da = tokio::spawn(async move {
        let cell = tokio::sync::OnceCell::new();
        recover_shard_read_only(
            &ds_da,
            &details_da,
            storage_da,
            base_da,
            shard_a,
            &cfg_da,
            ReadOnlyIndexMode::Maintained,
            0,
            budget_da,
            &cell,
        )
        .await
    });

    entered_create_gen2.notified().await;
    assert_eq!(live_d.load(Ordering::SeqCst), 1);

    let ds_db = dataset.clone();
    let details_db = details.clone();
    let storage_db = storage.clone();
    let base_db = base_path.clone();
    let cfg_db = cfg_d.clone();
    let budget_db = budget_d.clone();
    let task_db = tokio::spawn(async move {
        let cell = tokio::sync::OnceCell::new();
        recover_shard_read_only(
            &ds_db,
            &details_db,
            storage_db,
            base_db,
            shard_b,
            &cfg_db,
            ReadOnlyIndexMode::Maintained,
            0,
            budget_db,
            &cell,
        )
        .await
    });

    tokio::time::sleep(Duration::from_millis(50)).await;
    task_da.abort();
    let _ = task_da.await;

    {
        let mut guard = release_create_gen2.lock().unwrap();
        *guard = true;
        release_create_cv.notify_all();
    }

    let (rec_db, lease_db) = task_db
        .await
        .unwrap()
        .unwrap()
        .expect("sibling Shard B must recover cleanly after create cancellation");
    assert_eq!(
        obs_live_d.load(Ordering::SeqCst),
        0,
        "Shard A's gen 1 + newly created gen 2 index must be dropped BEFORE unlocking index_gate"
    );
    assert_eq!(
        obs_weaks_d.load(Ordering::SeqCst),
        0,
        "Shard A's frozen gen 1 batch ownership must be dropped BEFORE unlocking index_gate"
    );
    drop(rec_db);
    drop(lease_db);
    assert_eq!(live_d.load(Ordering::SeqCst), 0);
    assert_eq!(budget_d.reserved(), 0);
}

#[tokio::test]
async fn test_read_only_recovery_slot_inclusive_resident_bytes_and_fts_no_bg_maintenance() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let vector_dim = 4;
    let schema = create_test_schema(vector_dim);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(
            [Ok(create_test_batch(&schema, 0, 10, vector_dim))],
            schema.clone(),
        ),
        uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_string()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    let shard_id = Uuid::new_v4();

    // Seed initial manifest.
    let w = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .open()
        .await
        .unwrap();
    w.close().await.unwrap();

    // Write 2 distinct stamped generations (gen 1 -> frozen, gen 2 -> active)
    // with 4 batches each so slot-inclusive accounting and FTS
    // `background_maintenance == false` are deterministically verified across
    // BOTH active and frozen generations!
    let mut storage_fields: Vec<Arc<Field>> = schema.fields().iter().cloned().collect();
    storage_fields.push(Arc::new(Field::new("_tombstone", DataType::Boolean, false)));
    let storage_schema = Arc::new(ArrowSchema::new(storage_fields));
    let with_tombstone = |batch: RecordBatch| -> RecordBatch {
        let mut cols = batch.columns().to_vec();
        cols.push(Arc::new(arrow_array::BooleanArray::from(vec![
            false;
            batch
                .num_rows(
                )
        ])));
        RecordBatch::try_new(storage_schema.clone(), cols).unwrap()
    };
    for i in 0..8usize {
        let generation = if i < 4 { 1 } else { 2 };
        let batch = with_tombstone(create_test_batch(
            &schema,
            100 + (i as i64) * 10,
            10,
            vector_dim,
        ));
        write_raw_wal_entry(
            &dataset,
            shard_id,
            (i + 1) as u64,
            1,
            false,
            Some(generation),
            &[batch],
        )
        .await;
    }

    let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
    let mut cfg = ShardWriterConfig::default();
    cfg.apply_table_defaults(&details.writer_config_defaults, false)
        .unwrap();
    cfg.max_memtable_batches = 256;
    cfg.max_memtable_rows = 100;
    let budget = RecoveryBudgetController::new(Some(64 * 1024 * 1024), None);
    let cell = tokio::sync::OnceCell::new();

    let (rec, lease) = recover_shard_read_only(
        &dataset,
        &details,
        dataset.storage(None).await.unwrap(),
        dataset.branch_location().path,
        shard_id,
        &cfg,
        ReadOnlyIndexMode::Maintained,
        3,
        budget.clone(),
        &cell,
    )
    .await
    .unwrap()
    .unwrap();

    let mem = rec.in_memory.as_ref().unwrap();
    assert!(
        !mem.frozen.is_empty(),
        "test must force at least one frozen generation to verify active+frozen slot accounting"
    );
    let expected_slot_inclusive = memtable_ref_accounted_bytes(&mem.active)
        + mem
            .frozen
            .iter()
            .map(memtable_ref_accounted_bytes)
            .sum::<usize>();
    let without_slots =
        mem.active.resident_bytes() + mem.frozen.iter().map(|m| m.resident_bytes()).sum::<usize>();
    assert_eq!(rec.resident_bytes(), expected_slot_inclusive);
    assert_eq!(
        rec.resident_bytes() - without_slots,
        BatchStore::slots_bytes(256) * (1 + mem.frozen.len()),
        "slot-inclusive delta must cover active plus every frozen generation"
    );
    assert_eq!(
        budget.reserved(),
        rec.resident_bytes(),
        "SharedMemoryBudget charged bytes must exactly match ReadOnlyShardRecovery::resident_bytes()"
    );
    assert!(budget.peak_reserved() >= rec.resident_bytes());

    // Verify FTS index built for recovery has background_maintenance == false
    // on BOTH active and every frozen generation!
    for mt in std::iter::once(&mem.active).chain(mem.frozen.iter()) {
        let fts_arc = mt
            .index_store
            .get_index("text_fts")
            .expect("text_fts must be rebuilt");
        let fts = (fts_arc.as_ref() as &dyn std::any::Any)
            .downcast_ref::<FtsMemIndex>()
            .expect("text_fts must be FtsMemIndex");
        assert!(
            !fts.background_maintenance(),
            "recovery-built FtsMemIndex must disable background_maintenance on gen {}",
            mt.generation
        );
    }

    drop(lease);
    assert_eq!(budget.reserved(), 0);
}

// =============================================================================
// 8. Maintained indexes, schema evolution, Blob v2, non-PK, WAL-only, and
//    compile-time backward-compatibility fixtures
// =============================================================================

#[tokio::test]
async fn test_read_only_recovery_maintained_indexes_non_pk_wal_only_and_compat() {
    // 8a. Maintained BTree + FTS + HNSW indexes rebuilt and queryable via LsmScanner.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let vector_dim = 8;
    let schema = create_test_schema(vector_dim);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(
            [Ok(create_test_batch(&schema, 0, 20, vector_dim))],
            schema.clone(),
        ),
        uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_string()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &VectorIndexParams::with_ivf_pq_params(
                MetricType::L2,
                IvfBuildParams::new(2),
                PQBuildParams::new(2, 8),
            ),
            true,
        )
        .await
        .unwrap();
    dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    let shard_id = Uuid::new_v4();

    let writer = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .with_max_wal_flush_interval(Duration::from_millis(5))
        .open()
        .await
        .unwrap();
    let unique_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![500])),
            Arc::new(
                FixedSizeListArray::try_new_from_values(
                    Float32Array::from(vec![1.0_f32; vector_dim as usize]),
                    vector_dim,
                )
                .unwrap(),
            ),
            Arc::new(StringArray::from(vec!["quasar_nebula_unflushed"])),
        ],
    )
    .unwrap();
    writer.put(vec![unique_batch]).await.unwrap();

    let reader_ds = Arc::new(Dataset::open(uri).await.unwrap());
    let rec = reader_ds
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default().with_writer_options(WriterOptions {
                hnsw_params: HashMap::from([("vec_idx".to_string(), HnswBuildParams::default())]),
                ..Default::default()
            }),
        )
        .await
        .unwrap()
        .unwrap();
    let dir_id = reader_ds
        .mem_wal_index_details()
        .await
        .unwrap()
        .unwrap()
        .dir_id;
    let snap = snapshot_from_recovery(&rec);
    let in_mem = rec.in_memory.clone().unwrap();

    // FTS query over recovered memtable finds the unflushed row!
    let fts_batches: Vec<RecordBatch> = LsmScanner::new(
        reader_ds.clone(),
        vec![snap.clone()],
        vec!["id".to_string()],
    )
    .with_mem_wal_dir_id(dir_id.clone())
    .with_in_memory_memtables(shard_id, in_mem.clone())
    .full_text_search(
        FullTextSearchQuery::new("quasar_nebula_unflushed".to_string())
            .with_column("text".to_string())
            .unwrap(),
    )
    .unwrap()
    .try_into_stream()
    .await
    .unwrap()
    .try_collect()
    .await
    .unwrap();
    let fts_ids: Vec<i64> = fts_batches
        .iter()
        .flat_map(|b| {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            (0..col.len()).map(|i| col.value(i)).collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(fts_ids, vec![500]);

    // Vector ANN query over recovered memtable finds the unflushed row!
    let query_vec = Float32Array::from(vec![1.0_f32; vector_dim as usize]);
    let ann_batches: Vec<RecordBatch> =
        LsmScanner::new(reader_ds.clone(), vec![snap], vec!["id".to_string()])
            .with_mem_wal_dir_id(dir_id)
            .with_in_memory_memtables(shard_id, in_mem)
            .nearest("vector", &query_vec, 1)
            .unwrap()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
    let ann_ids: Vec<i64> = ann_batches
        .iter()
        .flat_map(|b| {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            (0..col.len()).map(|i| col.value(i)).collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(ann_ids, vec![500]);

    writer.close().await.unwrap();

    // 8b. WAL-only mode (`enable_memtable = false`) rejected with InvalidInput.
    let err_wal_only = reader_ds
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default().with_writer_options(WriterOptions {
                enable_memtable: Some(false),
                ..Default::default()
            }),
        )
        .await
        .err()
        .expect("enable_memtable = false must be rejected");
    assert!(matches!(err_wal_only, Error::InvalidInput { .. }));

    // 8c. Non-PK Lance MemWAL table recovers cleanly.
    let dir_nopk = tempfile::tempdir().unwrap();
    let uri_nopk = dir_nopk.path().to_str().unwrap();
    let nopk_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Utf8, true),
    ]));
    let nopk_batch = RecordBatch::try_new(
        nopk_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(StringArray::from(vec!["base"])),
        ],
    )
    .unwrap();
    let nopk_ds = create_mem_wal_dataset(uri_nopk, nopk_schema.clone(), nopk_batch).await;
    let nopk_shard = Uuid::new_v4();
    let nopk_writer = nopk_ds
        .mem_wal_writer_builder(nopk_shard)
        .with_durable_write(true)
        .with_max_wal_flush_interval(Duration::from_millis(5))
        .open()
        .await
        .unwrap();
    let nopk_put = RecordBatch::try_new(
        nopk_schema,
        vec![
            Arc::new(Int64Array::from(vec![2])),
            Arc::new(StringArray::from(vec!["unflushed"])),
        ],
    )
    .unwrap();
    nopk_writer.put(vec![nopk_put]).await.unwrap();
    let nopk_rec = nopk_ds
        .recover_mem_wal_shard_read_only(nopk_shard, ReadOnlyRecoveryOptions::default())
        .await
        .unwrap()
        .unwrap();
    assert!(nopk_rec.in_memory.is_some());
    assert_eq!(
        nopk_rec.in_memory.unwrap().active.batch_store.total_rows(),
        1
    );
    nopk_writer.close().await.unwrap();

    // 8d. Legacy Packed/Dedicated Blob v2 prepared descriptor rejected cleanly.
    let dir_blob = tempfile::tempdir().unwrap();
    let uri_blob = dir_blob.path().to_str().unwrap();
    let blob_field = blob_field_with_options(
        "blob",
        true,
        BlobFieldOptions {
            inline_size_threshold: Some(4),
            dedicated_size_threshold: std::num::NonZeroUsize::new(8),
        },
    );
    let mut id_meta = HashMap::new();
    id_meta.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    let blob_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false).with_metadata(id_meta),
        blob_field,
    ]));
    let mut b_init = BlobArrayBuilder::new(1);
    b_init.push_bytes(b"ok").unwrap();
    let blob_init = RecordBatch::try_new(
        blob_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            b_init.finish().unwrap(),
        ],
    )
    .unwrap();
    let blob_ds = create_mem_wal_dataset(uri_blob, blob_schema.clone(), blob_init).await;
    let blob_shard = Uuid::new_v4();
    let bw = blob_ds
        .mem_wal_writer_builder(blob_shard)
        .with_durable_write(true)
        .open()
        .await
        .unwrap();
    bw.close().await.unwrap();

    // Craft a legacy Packed prepared blob descriptor batch (kind = 2, blob_id = 7).
    let prepared_schema = Arc::new(
        crate::blob::logical_to_prepared_blob_schema(
            crate::dataset::mem_wal::relax_non_pk_nullability(
                &crate::dataset::mem_wal::schema_with_tombstone(&blob_schema),
                &["id".to_string()],
            )
            .as_ref(),
        )
        .unwrap(),
    );
    let prepared_blob_field = prepared_schema.field_with_name("blob").unwrap();
    let DataType::Struct(blob_children) = prepared_blob_field.data_type() else {
        panic!("expected prepared blob struct");
    };
    let legacy_struct = arrow_array::StructArray::try_new(
        blob_children.clone(),
        vec![
            Arc::new(arrow_array::UInt8Array::from(vec![2u8])), // PreparedBlobKind::Packed
            Arc::new(arrow_array::LargeBinaryArray::from(vec![None::<&[u8]>])),
            Arc::new(arrow_array::StringArray::from(vec![None::<&str>])),
            Arc::new(arrow_array::UInt32Array::from(vec![Some(7u32)])),
            Arc::new(arrow_array::UInt64Array::from(vec![Some(0u64)])),
            Arc::new(arrow_array::UInt64Array::from(vec![Some(16u64)])),
        ],
        None,
    )
    .unwrap();
    let legacy_batch = RecordBatch::try_new(
        prepared_schema,
        vec![
            Arc::new(Int32Array::from(vec![2])),
            Arc::new(legacy_struct),
            Arc::new(arrow_array::BooleanArray::from(vec![false])),
        ],
    )
    .unwrap();
    write_raw_wal_entry(&blob_ds, blob_shard, 1, 1, false, Some(1), &[legacy_batch]).await;
    let blob_err = blob_ds
        .recover_mem_wal_shard_read_only(blob_shard, ReadOnlyRecoveryOptions::default())
        .await
        .err()
        .expect("legacy prepared blob descriptor must be rejected");
    assert!(
        matches!(blob_err, Error::InvalidInput { .. }),
        "got {blob_err:?}"
    );

    // 8e. Compile-time backward-compatibility fixtures:
    // (1) Dummy impl of DatasetMemWalExt without overriding the 2 new methods.
    struct DummyDataset;

    #[lance_derive::async_trait]
    impl DatasetMemWalExt for DummyDataset {
        fn initialize_mem_wal(&mut self) -> InitializeMemWalBuilder<'_> {
            unreachable!()
        }
        async fn mem_wal_writer(
            &self,
            _shard_id: Uuid,
            _config: ShardWriterConfig,
        ) -> Result<crate::dataset::mem_wal::ShardWriter> {
            unreachable!()
        }
        async fn refresh_mem_wal_index_configs(
            &self,
            _writer: &crate::dataset::mem_wal::ShardWriter,
        ) -> Result<Option<crate::dataset::mem_wal::FreezeFence>> {
            unreachable!()
        }
    }

    let dummy = DummyDataset;
    assert!(matches!(
        dummy
            .recover_mem_wal_shard_read_only(Uuid::new_v4(), ReadOnlyRecoveryOptions::default())
            .await,
        Err(Error::NotSupported { .. })
    ));
    assert!(matches!(
        dummy
            .recover_mem_wal_shards_read_only(&[Uuid::new_v4()], ReadOnlyRecoveryOptions::default())
            .await,
        Err(Error::NotSupported { .. })
    ));

    // (2) Struct-literal construction of MemIndexBuildContext with all existing
    //     public fields compiles unchanged.
    let lance_schema = LanceSchema::try_from(pk_id_name_schema().as_ref()).unwrap();
    let unit_params: &dyn MemIndexParams = &();
    let _ctx = MemIndexBuildContext {
        name: "compat_idx",
        schema: &lance_schema,
        field_ids: &[FieldId::from(0)],
        columns: &["id".to_string()],
        capacity_rows: 100,
        capacity_batches: 10,
        params: unit_params,
    };
}

#[tokio::test]
async fn test_read_only_recovery_schema_evolution_added_and_renamed_columns() {
    use crate::dataset::ColumnAlteration;
    use crate::dataset::NewColumnTransform;

    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let mut dataset =
        create_mem_wal_dataset(uri, schema.clone(), id_name_batch(&schema, &[(1, "base")])).await;
    let shard_id = Uuid::new_v4();

    // Write unflushed durable row under the original schema (`id`, `name`).
    let writer = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .with_max_wal_flush_interval(Duration::from_millis(5))
        .open()
        .await
        .unwrap();
    writer
        .put(vec![id_name_batch(&schema, &[(2, "before_evolve")])])
        .await
        .unwrap();

    // Evolve base schema: rename `name` -> `title` and add nullable column `score`.
    dataset
        .alter_columns(&[ColumnAlteration::new("name".to_string()).rename("title".to_string())])
        .await
        .unwrap();
    dataset
        .add_columns(
            NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![Field::new(
                "score",
                DataType::Int64,
                true,
            )]))),
            None,
            None,
        )
        .await
        .unwrap();

    // Fresh reader on evolved dataset recovers pre-evolution unflushed WAL row!
    let reader_ds = Arc::new(Dataset::open(uri).await.unwrap());
    let rec = reader_ds
        .recover_mem_wal_shard_read_only(shard_id, ReadOnlyRecoveryOptions::default())
        .await
        .unwrap()
        .unwrap();
    let dir_id = reader_ds
        .mem_wal_index_details()
        .await
        .unwrap()
        .unwrap()
        .dir_id;
    let snap = snapshot_from_recovery(&rec);
    let in_mem = rec.in_memory.clone().unwrap();
    let batches: Vec<RecordBatch> = LsmScanner::new(reader_ds, vec![snap], vec!["id".to_string()])
        .with_mem_wal_dir_id(dir_id)
        .with_in_memory_memtables(shard_id, in_mem)
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut titles = BTreeMap::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let title_col = batch
            .column_by_name("title")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let score_col = batch.column_by_name("score").unwrap();
        for i in 0..batch.num_rows() {
            assert!(score_col.is_null(i));
            titles.insert(ids.value(i), title_col.value(i).to_string());
        }
    }
    assert_eq!(
        titles,
        BTreeMap::from([(1, "base".to_string()), (2, "before_evolve".to_string()),])
    );

    writer.close().await.unwrap();
}

#[tokio::test]
async fn test_read_only_recovery_delayed_caller_resumption_destroys_frozen_before_sibling_enters() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(id_name_batch(&schema, &[(1, "base")]))], schema.clone()),
        uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["name"],
            IndexType::BTree,
            Some("name_btree".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();

    // Shard A has 2 generations (gen 1 frozen + gen 2 active) and overshoots on gen 2.
    // Shard B has 1 generation and waits behind Shard A on `index_gate`.
    let shard_a = Uuid::new_v4();
    let shard_b = Uuid::new_v4();
    for shard_id in [shard_a, shard_b] {
        let w = dataset
            .mem_wal_writer_builder(shard_id)
            .with_durable_write(true)
            .open()
            .await
            .unwrap();
        w.close().await.unwrap();
    }
    write_raw_wal_entry(
        &dataset,
        shard_a,
        1,
        1,
        false,
        Some(1),
        &[storage_batch(&[(10, "a_gen1", false)])],
    )
    .await;
    write_raw_wal_entry(
        &dataset,
        shard_a,
        2,
        1,
        false,
        Some(2),
        &[storage_batch(&[(20, "a_gen2", false)])],
    )
    .await;
    write_raw_wal_entry(
        &dataset,
        shard_b,
        1,
        1,
        false,
        Some(1),
        &[storage_batch(&[(30, "b_gen1", false)])],
    )
    .await;

    let live_instances = Arc::new(AtomicUsize::new(0));
    let observed_live_on_b_insert = Arc::new(AtomicUsize::new(usize::MAX));
    let a_entered_gen2 = Arc::new(Notify::new());
    let release_a = Arc::new(std::sync::Mutex::new(false));
    let release_cv = Arc::new(std::sync::Condvar::new());

    let live_hook = live_instances.clone();
    let obs_hook = observed_live_on_b_insert.clone();
    let entered_hook = a_entered_gen2.clone();
    let rel_hook = release_a.clone();
    let cv_hook = release_cv.clone();

    let overshoot_bytes = 256 * 1024;
    let mut registry = MemIndexRegistry::default();
    registry
        .replace_plugin(Arc::new(CountingPlugin {
            create_calls: Arc::new(AtomicUsize::new(0)),
            insert_calls: Arc::new(AtomicUsize::new(0)),
            live_instances: live_instances.clone(),
            reported_create_bytes: 0,
            reported_insert_bytes: overshoot_bytes,
            fail_insert_on_call: None,
            on_create_enter: None,
            on_insert_enter: Some(Arc::new(move |call, _batch| {
                if call == 2 {
                    // Shard A's gen 2 insert holds index_gate while gen 1 is frozen.
                    entered_hook.notify_one();
                    let mut guard = rel_hook.lock().unwrap();
                    while !*guard {
                        guard = cv_hook.wait(guard).unwrap();
                    }
                } else if call == 3 {
                    // Shard B enters insert immediately after Shard A unlocked index_gate.
                    // Shard A's gen 1 (frozen) AND gen 2 (active) MUST already be dropped,
                    // leaving ONLY Shard B's single live index instance (live == 1)!
                    obs_hook.store(live_hook.load(Ordering::SeqCst), Ordering::SeqCst);
                }
            })),
        }))
        .unwrap();

    let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
    let storage = dataset.storage(None).await.unwrap();
    let base_path = dataset.branch_location().path;
    let shell_floor = pk_bloom_filter_bytes() + BatchStore::slots_bytes(8);
    // Budget fits 1 gen (Shard B), or Shard A gen 1 + Shard A gen 2 shell + Shard B shell,
    // but Shard A's gen 2 insert pushes total over limit!
    let limit = shell_floor * 3 + overshoot_bytes + 64 * 1024;
    let budget = RecoveryBudgetController::new(Some(limit), None);
    let mut cfg = ShardWriterConfig::new_with_registry(Uuid::nil(), registry);
    cfg.max_memtable_batches = 8;

    // Drive Shard A manually via a pinned future we deliberately STOP polling
    // while its blocking worker fails and unlocks `index_gate`!
    let ds_a = dataset.clone();
    let details_a = details.clone();
    let storage_a = storage.clone();
    let base_a = base_path.clone();
    let cfg_a = cfg.clone();
    let budget_a = budget.clone();
    let mut fut_a = Box::pin(async move {
        let cell = tokio::sync::OnceCell::new();
        recover_shard_read_only(
            &ds_a,
            &details_a,
            storage_a,
            base_a,
            shard_a,
            &cfg_a,
            ReadOnlyIndexMode::Maintained,
            0,
            budget_a,
            &cell,
        )
        .await
    });

    // Poll fut_a until Shard A enters gen 2 insert (and is parked on release_cv).
    let notify = a_entered_gen2.notified();
    tokio::pin!(notify);
    tokio::select! {
        _ = &mut notify => {},
        _ = &mut fut_a => panic!("fut_a should not complete before release_cv"),
    }

    // Now spawn Shard B while fut_a is NOT polled (simulating delayed async caller resumption!).
    let ds_b = dataset.clone();
    let details_b = details.clone();
    let storage_b = storage.clone();
    let base_b = base_path.clone();
    let cfg_b = cfg.clone();
    let budget_b = budget.clone();
    let task_b = tokio::spawn(async move {
        let cell = tokio::sync::OnceCell::new();
        recover_shard_read_only(
            &ds_b,
            &details_b,
            storage_b,
            base_b,
            shard_b,
            &cfg_b,
            ReadOnlyIndexMode::Maintained,
            0,
            budget_b,
            &cell,
        )
        .await
    });

    // Give Shard B time to allocate its shell/index and queue behind index_gate, then release Shard A.
    tokio::time::sleep(Duration::from_millis(50)).await;
    {
        let mut guard = release_a.lock().unwrap();
        *guard = true;
        release_cv.notify_all();
    }

    // Shard B MUST complete cleanly while fut_a is STILL suspended/unpolled,
    // and MUST have observed live_instances == 1 (only Shard B; Shard A's gen 1
    // frozen + gen 2 active were 100% destroyed before index_gate unlocked!).
    let res_b = task_b.await.unwrap().unwrap().unwrap();
    assert_eq!(
        observed_live_on_b_insert.load(Ordering::SeqCst),
        1,
        "Shard A's active + frozen indexes must be destroyed before index_gate unlocks"
    );
    drop(res_b);

    // Only now resume fut_a and verify it returns the overshoot Execution error.
    let err_a = fut_a
        .await
        .err()
        .expect("Shard A must return overshoot error");
    assert!(matches!(err_a, Error::Execution { .. }), "got {err_a:?}");
    assert_eq!(live_instances.load(Ordering::SeqCst), 0);
    assert_eq!(budget.reserved(), 0);
}

// =============================================================================
// 9. Track 2A: ReadOnlyIndexMode::PrimaryKeyOnly, RecoveryMemoryBudget,
//    next_wal_position, incremental budgeted IPC decode, lazy WriterSchema
//    pre-admission, dynamic BatchStore growth, and manifest.version coherence
// =============================================================================

#[derive(Debug)]
struct TestExternalBudget {
    limit: usize,
    held: AtomicUsize,
    peak: AtomicUsize,
    grow_calls: AtomicUsize,
    events: std::sync::Mutex<Vec<(char, usize)>>,
    use_backpressure_error: bool,
}

impl TestExternalBudget {
    fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            held: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            grow_calls: AtomicUsize::new(0),
            events: std::sync::Mutex::new(Vec::new()),
            use_backpressure_error: false,
        })
    }

    fn with_backpressure_error(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            held: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            grow_calls: AtomicUsize::new(0),
            events: std::sync::Mutex::new(Vec::new()),
            use_backpressure_error: true,
        })
    }

    fn held(&self) -> usize {
        self.held.load(Ordering::Acquire)
    }

    fn peak(&self) -> usize {
        self.peak.load(Ordering::Acquire)
    }

    fn grow_calls(&self) -> usize {
        self.grow_calls.load(Ordering::Acquire)
    }

    fn events(&self) -> Vec<(char, usize)> {
        self.events.lock().unwrap().clone()
    }
}

#[derive(Debug)]
struct TestExternalReservation {
    budget: Arc<TestExternalBudget>,
    bytes: usize,
}

#[derive(Debug, Clone)]
struct TestExternalBudgetHandle(Arc<TestExternalBudget>);

impl RecoveryMemoryBudget for TestExternalBudgetHandle {
    fn new_reservation(&self) -> Box<dyn RecoveryMemoryReservation> {
        Box::new(TestExternalReservation {
            budget: Arc::clone(&self.0),
            bytes: 0,
        })
    }
}

impl RecoveryMemoryReservation for TestExternalReservation {
    fn bytes(&self) -> usize {
        self.bytes
    }

    fn try_grow(&mut self, additional: usize) -> Result<()> {
        if additional == 0 {
            return Ok(());
        }
        self.budget.grow_calls.fetch_add(1, Ordering::AcqRel);
        loop {
            let cur = self.budget.held.load(Ordering::Acquire);
            let Some(next) = cur.checked_add(additional) else {
                return Err(if self.budget.use_backpressure_error {
                    Error::backpressure("test external budget overflow")
                } else {
                    Error::execution("test external budget overflow")
                });
            };
            if next > self.budget.limit {
                return Err(if self.budget.use_backpressure_error {
                    Error::backpressure(format!(
                        "test external budget exceeded: limit={}, needed={}",
                        self.budget.limit, next
                    ))
                } else {
                    Error::execution(format!(
                        "test external budget exceeded: limit={}, needed={}",
                        self.budget.limit, next
                    ))
                });
            }
            if self
                .budget
                .held
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                self.budget.peak.fetch_max(next, Ordering::AcqRel);
                self.bytes += additional;
                self.budget.events.lock().unwrap().push(('+', next));
                return Ok(());
            }
        }
    }

    fn shrink(&mut self, target: usize) {
        if target < self.bytes {
            let release = self.bytes - target;
            let prev = self.budget.held.fetch_sub(release, Ordering::AcqRel);
            self.bytes = target;
            self.budget
                .events
                .lock()
                .unwrap()
                .push(('-', prev - release));
        }
    }

    fn absorb(&mut self, other: Box<dyn RecoveryMemoryReservation>) {
        let mut other = other
            .into_any()
            .downcast::<Self>()
            .expect("absorb must receive reservation from same TestExternalBudget");
        assert!(Arc::ptr_eq(&self.budget, &other.budget));
        self.bytes += other.bytes;
        other.bytes = 0;
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send + Sync> {
        self
    }
}

impl Drop for TestExternalReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let prev = self.budget.held.fetch_sub(self.bytes, Ordering::AcqRel);
            self.budget
                .events
                .lock()
                .unwrap()
                .push(('D', prev - self.bytes));
            self.bytes = 0;
        }
    }
}

#[derive(Debug, Default)]
struct IoCounters {
    wal_heads: AtomicUsize,
    wal_gets: AtomicUsize,
    any_io: AtomicUsize,
}

#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn StorageBackend>,
    counters: Arc<IoCounters>,
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("counting_store")
    }
}

#[async_trait::async_trait]
impl StorageBackend for CountingStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> storage::Result<PutResult> {
        self.counters.any_io.fetch_add(1, Ordering::AcqRel);
        self.inner.put_opts(location, payload, opts).await
    }
    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: PutMultipartOptions,
    ) -> storage::Result<Box<dyn MultipartUpload>> {
        self.counters.any_io.fetch_add(1, Ordering::AcqRel);
        self.inner.put_multipart_opts(location, opts).await
    }
    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: GetOptions,
    ) -> storage::Result<GetResult> {
        self.counters.any_io.fetch_add(1, Ordering::AcqRel);
        if location.as_ref().contains("/wal/") {
            if options.head {
                self.counters.wal_heads.fetch_add(1, Ordering::AcqRel);
            } else {
                self.counters.wal_gets.fetch_add(1, Ordering::AcqRel);
            }
        }
        self.inner.get_opts(location, options).await
    }
    fn delete_stream(
        &self,
        locations: BoxStream<'static, storage::Result<ObjectPath>>,
    ) -> BoxStream<'static, storage::Result<ObjectPath>> {
        self.counters.any_io.fetch_add(1, Ordering::AcqRel);
        self.inner.delete_stream(locations)
    }
    fn list(&self, prefix: Option<&ObjectPath>) -> BoxStream<'static, storage::Result<ObjectMeta>> {
        self.counters.any_io.fetch_add(1, Ordering::AcqRel);
        self.inner.list(prefix)
    }
    fn list_with_offset(
        &self,
        prefix: Option<&ObjectPath>,
        offset: &ObjectPath,
    ) -> BoxStream<'static, storage::Result<ObjectMeta>> {
        self.counters.any_io.fetch_add(1, Ordering::AcqRel);
        self.inner.list_with_offset(prefix, offset)
    }
    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> storage::Result<ListResult> {
        self.counters.any_io.fetch_add(1, Ordering::AcqRel);
        self.inner.list_with_delimiter(prefix).await
    }
    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> storage::Result<PaginatedListResult> {
        self.counters.any_io.fetch_add(1, Ordering::AcqRel);
        self.inner.list_paginated(prefix, options).await
    }
    async fn get_ranges(
        &self,
        location: &ObjectPath,
        ranges: &[std::ops::Range<u64>],
    ) -> storage::Result<Vec<bytes::Bytes>> {
        self.counters.any_io.fetch_add(1, Ordering::AcqRel);
        self.inner.get_ranges(location, ranges).await
    }
    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        opts: CopyOptions,
    ) -> storage::Result<()> {
        self.counters.any_io.fetch_add(1, Ordering::AcqRel);
        self.inner.copy_opts(from, to, opts).await
    }
    async fn rename_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        opts: RenameOptions,
    ) -> storage::Result<()> {
        self.counters.any_io.fetch_add(1, Ordering::AcqRel);
        self.inner.rename_opts(from, to, opts).await
    }
}

#[derive(Debug)]
struct CountingWrapper(Arc<IoCounters>);

impl BackendWrapper for CountingWrapper {
    fn wrap(&self, _prefix: &str, inner: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(CountingStore {
            inner,
            counters: Arc::clone(&self.0),
        })
    }
}

async fn open_with_counting_store(uri: &str) -> (Arc<Dataset>, Arc<IoCounters>) {
    let counters = Arc::new(IoCounters::default());
    let params = ReadParams {
        store_params: Some(StorageParams {
            backend_wrappers: vec![Arc::new(CountingWrapper(Arc::clone(&counters)))],
            ..Default::default()
        }),
        ..Default::default()
    };
    let ds = DatasetBuilder::from_uri(uri)
        .with_read_params(params)
        .load()
        .await
        .unwrap();
    // Reset counters after open so we measure only recovery I/O.
    counters.any_io.store(0, Ordering::SeqCst);
    counters.wal_heads.store(0, Ordering::SeqCst);
    counters.wal_gets.store(0, Ordering::SeqCst);
    (Arc::new(ds), counters)
}

#[tokio::test]
async fn test_read_only_recovery_maintained_with_external_budget_fails_fast_zero_io() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let _dataset =
        create_mem_wal_dataset(uri, schema.clone(), id_name_batch(&schema, &[(1, "base")])).await;
    let shard_id = Uuid::new_v4();

    let (reader_ds, counters) = open_with_counting_store(uri).await;
    let ext = TestExternalBudget::new(64 * 1024 * 1024);
    let opts = ReadOnlyRecoveryOptions::default()
        .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ext))));

    let err_single = reader_ds
        .recover_mem_wal_shard_read_only(shard_id, opts.clone())
        .await
        .err()
        .expect("(Maintained, Some(ext)) must fail fast on single-shard recovery");
    assert!(
        matches!(err_single, Error::InvalidInput { .. }),
        "expected Error::InvalidInput, got {err_single:?}"
    );
    assert_eq!(counters.any_io.load(Ordering::SeqCst), 0);
    assert_eq!(ext.grow_calls(), 0);
    assert_eq!(ext.held(), 0);

    let err_multi = reader_ds
        .recover_mem_wal_shards_read_only(&[shard_id], opts)
        .await
        .err()
        .expect("(Maintained, Some(ext)) must fail fast on multi-shard recovery");
    assert!(
        matches!(err_multi, Error::InvalidInput { .. }),
        "expected Error::InvalidInput, got {err_multi:?}"
    );
    assert_eq!(counters.any_io.load(Ordering::SeqCst), 0);
    assert_eq!(ext.grow_calls(), 0);
    assert_eq!(ext.held(), 0);
}

#[tokio::test]
async fn test_read_only_recovery_pk_only_skips_secondary_grows_batch_store_and_clone_guard() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let vector_dim = 4;
    let schema = create_test_schema(vector_dim);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(
            [Ok(create_test_batch(&schema, 0, 10, vector_dim))],
            schema.clone(),
        ),
        uri,
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_string()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    let shard_id = Uuid::new_v4();

    // Seed initial manifest.
    let w = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .open()
        .await
        .unwrap();
    w.close().await.unwrap();

    // Write 35 multi-batch WAL entries (2 batches per entry = 70 batches > 64)
    // in generation 1, forcing dynamic `BatchStore` doubling `64 -> 128` while
    // preserving multi-batch `end_of_write` boundaries (`false` on even slots,
    // `true` on odd slots).
    let mut storage_fields: Vec<Arc<Field>> = schema.fields().iter().cloned().collect();
    storage_fields.push(Arc::new(Field::new("_tombstone", DataType::Boolean, false)));
    let storage_schema = Arc::new(ArrowSchema::new(storage_fields));
    let with_tombstone = |batch: RecordBatch| -> RecordBatch {
        let mut cols = batch.columns().to_vec();
        cols.push(Arc::new(arrow_array::BooleanArray::from(vec![
            false;
            batch
                .num_rows(
                )
        ])));
        RecordBatch::try_new(storage_schema.clone(), cols).unwrap()
    };
    for pos in 1..=35u64 {
        let b1 = with_tombstone(create_test_batch(
            &schema,
            1000 + (pos as i64) * 2,
            1,
            vector_dim,
        ));
        let b2 = with_tombstone(create_test_batch(
            &schema,
            1000 + (pos as i64) * 2 + 1,
            1,
            vector_dim,
        ));
        write_raw_wal_entry(&dataset, shard_id, pos, 1, false, Some(1), &[b1, b2]).await;
    }

    let reader_ds = Arc::new(Dataset::open(uri).await.unwrap());
    let ext = TestExternalBudget::new(64 * 1024 * 1024);
    let mut rec = reader_ds
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ext)))),
        )
        .await
        .unwrap()
        .unwrap();

    assert_eq!(rec.next_wal_position, 36);
    let mem = rec.in_memory.as_ref().unwrap();
    assert!(mem.frozen.is_empty());
    assert_eq!(mem.active.generation, 1);
    assert_eq!(mem.active.batch_store.len(), 70);
    assert_eq!(mem.active.batch_store.capacity(), 128);
    assert!(
        mem.active.index_store.get_index("text_fts").is_none(),
        "PrimaryKeyOnly must skip secondary FTS index rebuild"
    );
    // Verify `end_of_write` preserved across `BatchStore::copy_to_capacity(64 -> 128)`.
    for i in 0..70usize {
        assert_eq!(
            mem.active.batch_store.is_end_of_write(i),
            i % 2 == 1,
            "BatchStore::copy_to_capacity must preserve multi-batch end_of_write at slot {i}"
        );
    }
    assert!(
        rec.charged_bytes() > rec.resident_bytes(),
        "external charged_bytes ({}) must include metadata/array overhead above resident_bytes ({})",
        rec.charged_bytes(),
        rec.resident_bytes()
    );
    assert_eq!(ext.held(), rec.charged_bytes());

    // Clone guard: extracting while a sibling clone exists MUST return InvalidInput
    // without detaching the reservation.
    let sibling = rec.clone();
    let clone_err = rec
        .take_memory_reservation()
        .expect_err("take_memory_reservation must fail while sibling clone exists");
    assert!(matches!(clone_err, Error::InvalidInput { .. }));
    assert_eq!(ext.held(), rec.charged_bytes());
    drop(sibling);

    // Unique owner extraction succeeds, and dropping `in_memory` then `res` releases 100%.
    let charged = rec.charged_bytes();
    let res = rec
        .take_memory_reservation()
        .unwrap()
        .expect("unique owner must receive live external reservation");
    assert_eq!(res.bytes(), charged);
    assert_eq!(rec.charged_bytes(), 0);
    assert_eq!(ext.held(), charged);
    assert!(rec.take_memory_reservation().unwrap().is_none());
    assert_eq!(rec.charged_bytes(), 0);
    drop(rec);
    assert_eq!(ext.held(), charged);
    drop(res);
    assert_eq!(ext.held(), 0);
}

#[tokio::test]
async fn test_read_only_recovery_zero_budget_absent_vs_skipped_only_and_dual_cap_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let dataset =
        create_mem_wal_dataset(uri, schema.clone(), id_name_batch(&schema, &[(1, "base")])).await;
    let shard_absent = Uuid::new_v4();
    let shard_skipped = Uuid::new_v4();

    for sid in [shard_absent, shard_skipped] {
        let w = dataset
            .mem_wal_writer_builder(sid)
            .with_durable_write(true)
            .open()
            .await
            .unwrap();
        w.close().await.unwrap();
    }

    // Write a skipped-only empty fence sentinel at position 1 of `shard_skipped`.
    {
        let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
        let storage = dataset.storage(None).await.unwrap();
        let base_path = dataset.branch_location().path;
        let path =
            shard_wal_path(&base_path, &details.dir_id, &shard_skipped).join(wal_entry_filename(1));
        let mut metadata = HashMap::new();
        metadata.insert(WRITER_EPOCH_KEY.to_string(), "1".to_string());
        metadata.insert(
            crate::dataset::mem_wal::FENCE_SENTINEL_KEY.to_string(),
            "true".to_string(),
        );
        let sentinel_schema = Arc::new(ArrowSchema::new_with_metadata(
            arrow_schema::Fields::empty(),
            metadata,
        ));
        let mut bytes = Vec::new();
        StreamWriter::try_new(&mut bytes, &sentinel_schema)
            .unwrap()
            .finish()
            .unwrap();
        storage.put(&path, &bytes).await.unwrap();
    }

    let (reader_ds, counters) = open_with_counting_store(uri).await;

    // 1. Clean shard with ABSENT tail succeeds under 0-byte external budget.
    let zero_ext = TestExternalBudget::new(0);
    let mut rec_absent = reader_ds
        .recover_mem_wal_shard_read_only(
            shard_absent,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&zero_ext)))),
        )
        .await
        .unwrap()
        .unwrap();
    assert!(rec_absent.in_memory.is_none());
    assert_eq!(rec_absent.next_wal_position, 1);
    assert_eq!(rec_absent.charged_bytes(), 0);
    assert!(rec_absent.take_memory_reservation().unwrap().is_none());
    assert_eq!(zero_ext.held(), 0);
    assert_eq!(counters.wal_gets.load(Ordering::SeqCst), 0);

    // 2. Skipped-only tail under default `memory_budget: None` + `max_resident_bytes: Some(0)`
    //    succeeds and advances `next_wal_position == 2` with ZERO WAL stat/HEAD calls.
    counters.wal_heads.store(0, Ordering::SeqCst);
    counters.wal_gets.store(0, Ordering::SeqCst);
    let rec_def_skip = reader_ds
        .recover_mem_wal_shard_read_only(
            shard_skipped,
            ReadOnlyRecoveryOptions::default().with_max_resident_bytes(0),
        )
        .await
        .unwrap()
        .unwrap();
    assert!(rec_def_skip.in_memory.is_none());
    assert_eq!(rec_def_skip.next_wal_position, 2);
    assert_eq!(
        counters.wal_heads.load(Ordering::SeqCst),
        0,
        "default memory_budget: None must issue 0 WAL stat/HEAD calls"
    );

    // 3. Skipped-only tail under 0-byte external budget fails closed BEFORE GET (`wal_gets == 0`).
    counters.wal_heads.store(0, Ordering::SeqCst);
    counters.wal_gets.store(0, Ordering::SeqCst);
    let err_zero_skip = reader_ds
        .recover_mem_wal_shard_read_only(
            shard_skipped,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&zero_ext)))),
        )
        .await
        .err()
        .expect("0-byte external budget must refuse downloading non-empty skipped WAL object");
    assert!(matches!(err_zero_skip, Error::Execution { .. }));
    assert_eq!(counters.wal_heads.load(Ordering::SeqCst), 1);
    assert_eq!(
        counters.wal_gets.load(Ordering::SeqCst),
        0,
        "oversized WAL rejection under external budget must happen before GET"
    );
    assert_eq!(zero_ext.held(), 0);

    // 4. Dual-cap (`max_resident_bytes: Some(0)` + ample external budget): local CAS rejects
    //    WITHOUT calling `ext.try_grow` (`grow_calls == 0`).
    let ample_ext = TestExternalBudget::new(64 * 1024 * 1024);
    let err_dual_local = reader_ds
        .recover_mem_wal_shard_read_only(
            shard_skipped,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_max_resident_bytes(0)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ample_ext)))),
        )
        .await
        .err()
        .expect("dual-cap with local cap 0 must reject");
    assert!(matches!(err_dual_local, Error::Execution { .. }));
    assert_eq!(
        ample_ext.grow_calls(),
        0,
        "local cap CAS check must happen before external try_grow"
    );

    // 5. Dual-cap where local cap admits but external rejects with custom Error::Backpressure:
    //    propagates Backpressure verbatim and rolls back local_reserved to 0.
    let bp_ext = TestExternalBudget::with_backpressure_error(1);
    let details = reader_ds.mem_wal_index_details().await.unwrap().unwrap();
    let mut cfg = ShardWriterConfig::default();
    cfg.apply_table_defaults(&details.writer_config_defaults, false)
        .unwrap();
    let dual_ctrl = RecoveryBudgetController::new(
        Some(64 * 1024 * 1024),
        Some(Arc::new(TestExternalBudgetHandle(Arc::clone(&bp_ext)))),
    );
    let cell = tokio::sync::OnceCell::new();
    let err_bp = recover_shard_read_only(
        &reader_ds,
        &details,
        reader_ds.storage(None).await.unwrap(),
        reader_ds.branch_location().path,
        shard_skipped,
        &cfg,
        ReadOnlyIndexMode::PrimaryKeyOnly,
        0,
        Arc::clone(&dual_ctrl),
        &cell,
    )
    .await
    .err()
    .expect("external Backpressure error must abort recovery");
    assert!(
        matches!(err_bp, Error::Backpressure { .. }),
        "external error variant must propagate verbatim, got {err_bp:?}"
    );
    assert_eq!(
        dual_ctrl.reserved(),
        0,
        "local_reserved must roll back atomically on external try_grow failure"
    );
    assert_eq!(bp_ext.held(), 0);

    // 6. Ample external budget on skipped-only tail succeeds with `in_memory: None`, `held == 0`,
    //    and advanced `next_wal_position == 2`.
    let rec_ok_skip = reader_ds
        .recover_mem_wal_shard_read_only(
            shard_skipped,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ample_ext)))),
        )
        .await
        .unwrap()
        .unwrap();
    assert!(rec_ok_skip.in_memory.is_none());
    assert_eq!(rec_ok_skip.next_wal_position, 2);
    assert_eq!(rec_ok_skip.charged_bytes(), 0);
    assert_eq!(ample_ext.held(), 0);
}

/// Minimal XXH32 of a 2-byte slice `[flg, bd]` (seed 0) for standard LZ4 frame
/// header checksums (`(xxh32 >> 8) as u8`).
fn lz4_header_checksum(flg: u8, bd: u8) -> u8 {
    const P1: u32 = 0x9E37_79B1;
    const P2: u32 = 0x85EB_CA77;
    const P3: u32 = 0xC2B2_AE3D;
    const P5: u32 = 0x1656_67B1;
    let mut h = P5.wrapping_add(2);
    for b in [flg, bd] {
        h = h
            .wrapping_add((b as u32).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
    }
    h ^= h >> 15;
    h = h.wrapping_mul(P2);
    h ^= h >> 13;
    h = h.wrapping_mul(P3);
    h ^= h >> 16;
    ((h >> 8) & 0xFF) as u8
}

/// Encode a uniform byte run (`byte` repeated `len` times, `len >= 32`) as a
/// valid standard compressed LZ4 frame with 4 MiB max block size (`BD = 0x70`)
/// and either independent (`FLG = 0x60`) or linked (`FLG = 0x40`) blocks.
/// `last_literals` (5..=14) controls exact byte length for in-place patching.
fn encode_4mib_block_lz4_frame_repeated(
    byte: u8,
    len: usize,
    independent: bool,
    last_literals: usize,
) -> Vec<u8> {
    assert!((32..=4 * 1024 * 1024).contains(&len));
    assert!((5..=14).contains(&last_literals));
    let flg: u8 = if independent { 0x60 } else { 0x40 };
    let bd: u8 = 0x70; // 4 MiB max block size
    let hc = lz4_header_checksum(flg, bd);

    // LZ4 compressed block: 1 literal (`byte`), match offset = 1 covering
    // `len - 1 - last_literals` bytes, then `last_literals` final literal bytes.
    let match_len = len - 1 - last_literals;
    assert!(match_len >= 19);
    let extra_match = match_len - 19;
    let mut blk = Vec::with_capacity(extra_match / 255 + 24);
    blk.push(0x1F); // 1 literal, match_len = 15 + 4 + extra_match
    blk.push(byte);
    blk.extend_from_slice(&1u16.to_le_bytes()); // offset = 1
    blk.resize(blk.len() + extra_match / 255, 0xFF);
    blk.push((extra_match % 255) as u8);
    blk.push((last_literals as u8) << 4); // final `last_literals` literals, 0 match
    blk.resize(blk.len() + last_literals, byte);

    let mut out = Vec::with_capacity(blk.len() + 16);
    out.extend_from_slice(&0x184D_2204u32.to_le_bytes());
    out.push(flg);
    out.push(bd);
    out.push(hc);
    // Compressed block header (bit 31 = 0).
    out.extend_from_slice(&(blk.len() as u32).to_le_bytes());
    out.extend_from_slice(&blk);
    out.extend_from_slice(&0u32.to_le_bytes()); // EndMark
    out
}

/// Build an Arrow IPC WAL entry containing `batch` where the large 1 MiB repeated-byte
/// body buffer is encoded with `LZ4_FRAME` using 4 MiB blocks (independent or linked)
/// while keeping the FlatBuffers IPC framing 100% bit-for-bit intact via a standard
/// trailing LZ4 skippable frame (`0x184D2A50`).
fn build_4mib_lz4_ipc_wal_entry(
    batch: &RecordBatch,
    writer_epoch: u64,
    generation: u64,
    independent: bool,
    fill_byte: u8,
    target_len: usize,
) -> Vec<u8> {
    let mut metadata = batch.schema().metadata().clone();
    metadata.insert(WRITER_EPOCH_KEY.to_string(), writer_epoch.to_string());
    metadata.insert(GENERATION_KEY.to_string(), generation.to_string());
    let ipc_schema = Arc::new(ArrowSchema::new_with_metadata(
        batch.schema().fields().to_vec(),
        metadata,
    ));
    let relabeled = RecordBatch::try_new(ipc_schema.clone(), batch.columns().to_vec()).unwrap();

    // Emit a valid LZ4_FRAME-compressed IPC stream via arrow-ipc's StreamWriter.
    // `lz4_flex`'s default 64 KiB blocks split 1 MiB of repeated `fill_byte` into
    // 16 separate blocks (~4290 B), strictly larger than our single 4 MiB-block
    // compressed LZ4 frame (~4137 B) by >140 B, so we replace the frame in place
    // and pad to the exact original byte length with a standard LZ4 skippable frame.
    let mut stream = Vec::new();
    {
        let opts = arrow_ipc::writer::IpcWriteOptions::default()
            .try_with_compression(Some(arrow_ipc::CompressionType::LZ4_FRAME))
            .unwrap();
        let mut w = StreamWriter::try_new_with_options(&mut stream, &ipc_schema, opts).unwrap();
        w.write(&relabeled).unwrap();
        w.finish().unwrap();
    }

    // Locate Message 1 (RecordBatch) body and patch the 1 MiB buffer in place.
    let mut off = 0usize;
    let skip_msg = |buf: &[u8], pos: &mut usize| -> (usize, usize) {
        let mut mlen = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
        *pos += 4;
        if mlen == u32::MAX as usize {
            mlen = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
            *pos += 4;
        }
        let meta_start = *pos;
        let meta_end = meta_start + mlen;
        let msg = arrow_ipc::root_as_message(&buf[meta_start..meta_end]).unwrap();
        *pos = meta_end + msg.bodyLength() as usize;
        (meta_start, meta_end)
    };
    let _ = skip_msg(&stream, &mut off);
    let (rb_meta_start, rb_meta_end) = skip_msg(&stream, &mut off);
    let rb_msg = arrow_ipc::root_as_message(&stream[rb_meta_start..rb_meta_end]).unwrap();
    let rb_hdr = rb_msg.header_as_record_batch().unwrap();
    let mut patched = false;
    let mut patch_target = None;
    for buf_desc in rb_hdr.buffers().unwrap() {
        let s = rb_meta_end + buf_desc.offset() as usize;
        let l = buf_desc.length() as usize;
        if l > 8 {
            let uncomp_len = i64::from_le_bytes(stream[s..s + 8].try_into().unwrap());
            if uncomp_len as usize == target_len {
                patch_target = Some((s + 8, l - 8));
                break;
            }
        }
    }
    if let Some((frame_start, orig_frame_len)) = patch_target {
        let mut frame = encode_4mib_block_lz4_frame_repeated(fill_byte, target_len, independent, 5);
        assert!(
            orig_frame_len >= frame.len(),
            "expected lz4_flex frame ({orig_frame_len}) >= 4 MiB frame ({})",
            frame.len()
        );
        let diff = orig_frame_len - frame.len();
        if diff == 0 {
            // Exact match already.
        } else if diff < 8 {
            frame =
                encode_4mib_block_lz4_frame_repeated(fill_byte, target_len, independent, 5 + diff);
            assert_eq!(frame.len(), orig_frame_len);
        } else {
            let pad_payload = diff - 8;
            frame.extend_from_slice(&0x184D_2A50u32.to_le_bytes()); // LZ4 skippable frame magic
            frame.extend_from_slice(&(pad_payload as u32).to_le_bytes());
            frame.resize(orig_frame_len, 0);
        }
        stream[frame_start..frame_start + orig_frame_len].copy_from_slice(&frame);
        patched = true;
    }
    assert!(patched, "failed to locate 1 MiB LZ4 buffer in IPC stream");
    stream
}

#[tokio::test]
async fn test_read_only_recovery_lz4_4mib_independent_linked_and_zstd_budgeted_ipc() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut id_meta = HashMap::new();
    id_meta.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false).with_metadata(id_meta.clone()),
        Field::new("payload", DataType::Binary, true),
    ]));
    let init_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(arrow_array::BinaryArray::from_vec(vec![b"init"])),
        ],
    )
    .unwrap();
    let dataset = create_mem_wal_dataset(uri, schema.clone(), init_batch).await;

    let storage_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false).with_metadata(id_meta),
        Field::new("payload", DataType::Binary, true),
        Field::new("_tombstone", DataType::Boolean, false),
    ]));
    let one_mib_payload = vec![0x5Au8; 1024 * 1024];
    let big_batch = RecordBatch::try_new(
        storage_schema,
        vec![
            Arc::new(Int64Array::from(vec![42])),
            Arc::new(arrow_array::BinaryArray::from_vec(vec![
                one_mib_payload.as_slice(),
            ])),
            Arc::new(arrow_array::BooleanArray::from(vec![false])),
        ],
    )
    .unwrap();

    let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
    let storage = dataset.storage(None).await.unwrap();
    let base_path = dataset.branch_location().path;

    // Test BOTH 4 MiB independent (`8 MiB` scratch) AND 4 MiB linked (`12 MiB + 64 KiB` scratch).
    for (independent, tight_cap, ample_cap) in [
        (true, 6 * 1024 * 1024, 16 * 1024 * 1024),
        (false, 10 * 1024 * 1024, 20 * 1024 * 1024),
    ] {
        let shard_id = Uuid::new_v4();
        let w = dataset
            .mem_wal_writer_builder(shard_id)
            .with_durable_write(true)
            .open()
            .await
            .unwrap();
        w.close().await.unwrap();

        let wal_bytes = build_4mib_lz4_ipc_wal_entry(
            &big_batch,
            1,
            1,
            independent,
            0x5A,
            one_mib_payload.len(),
        );
        let path =
            shard_wal_path(&base_path, &details.dir_id, &shard_id).join(wal_entry_filename(1));
        storage.put(&path, &wal_bytes).await.unwrap();

        // Tight budget (well above `256 KiB + 1 MiB` but below 4 MiB-block frame scratch) MUST reject.
        let tight_ext = TestExternalBudget::new(tight_cap);
        let err = dataset
            .recover_mem_wal_shard_read_only(
                shard_id,
                ReadOnlyRecoveryOptions::default()
                    .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                    .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&tight_ext)))),
            )
            .await
            .err()
            .expect("4 MiB-block LZ4 frame must reject under budget below exact frame scratch");
        assert!(matches!(err, Error::Execution { .. }), "got {err:?}");
        assert_eq!(tight_ext.held(), 0);

        // Ample budget succeeds, verifies exact 1 MiB binary payload, and releases transient scratch.
        let ample_ext = TestExternalBudget::new(ample_cap);
        let rec = dataset
            .recover_mem_wal_shard_read_only(
                shard_id,
                ReadOnlyRecoveryOptions::default()
                    .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                    .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ample_ext)))),
            )
            .await
            .unwrap()
            .unwrap();
        assert!(
            rec.charged_bytes() < 3 * 1024 * 1024,
            "transient LZ4 FrameDecoder scratch must be released after decode (charged={})",
            rec.charged_bytes()
        );
        let stored_batch = rec
            .in_memory
            .as_ref()
            .unwrap()
            .active
            .batch_store
            .get_batch(0)
            .unwrap();
        let bin = stored_batch
            .column_by_name("payload")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::BinaryArray>()
            .unwrap();
        assert_eq!(bin.value(0), one_mib_payload.as_slice());
        drop(rec);
        assert_eq!(ample_ext.held(), 0);
    }

    // ZSTD compressed entry: reject under tight budget (< 1 MiB + 256 KiB scratch), succeed under ample.
    let zstd_shard = Uuid::new_v4();
    let w = dataset
        .mem_wal_writer_builder(zstd_shard)
        .with_durable_write(true)
        .open()
        .await
        .unwrap();
    w.close().await.unwrap();
    let mut zstd_meta = big_batch.schema().metadata().clone();
    zstd_meta.insert(WRITER_EPOCH_KEY.to_string(), "1".to_string());
    zstd_meta.insert(GENERATION_KEY.to_string(), "1".to_string());
    let zstd_schema = Arc::new(ArrowSchema::new_with_metadata(
        big_batch.schema().fields().to_vec(),
        zstd_meta,
    ));
    let zstd_relabeled =
        RecordBatch::try_new(zstd_schema.clone(), big_batch.columns().to_vec()).unwrap();
    let mut zstd_bytes = Vec::new();
    {
        let opts = arrow_ipc::writer::IpcWriteOptions::default()
            .try_with_compression(Some(arrow_ipc::CompressionType::ZSTD))
            .unwrap();
        let mut sw =
            StreamWriter::try_new_with_options(&mut zstd_bytes, &zstd_schema, opts).unwrap();
        sw.write(&zstd_relabeled).unwrap();
        sw.finish().unwrap();
    }
    assert!(
        zstd_bytes.len() < 32 * 1024,
        "1 MiB repeated bytes must compress tiny under ZSTD (got {})",
        zstd_bytes.len()
    );
    let zstd_path =
        shard_wal_path(&base_path, &details.dir_id, &zstd_shard).join(wal_entry_filename(1));
    storage.put(&zstd_path, &zstd_bytes).await.unwrap();

    let zstd_tight = TestExternalBudget::new(512 * 1024);
    let zstd_err = dataset
        .recover_mem_wal_shard_read_only(
            zstd_shard,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&zstd_tight)))),
        )
        .await
        .err()
        .expect("ZSTD 1 MiB decompressed payload must reject under 512 KiB budget");
    assert!(matches!(zstd_err, Error::Execution { .. }));
    assert_eq!(zstd_tight.held(), 0);

    let zstd_ample = TestExternalBudget::new(8 * 1024 * 1024);
    let zstd_rec = dataset
        .recover_mem_wal_shard_read_only(
            zstd_shard,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&zstd_ample)))),
        )
        .await
        .unwrap()
        .unwrap();
    let stored = zstd_rec
        .in_memory
        .as_ref()
        .unwrap()
        .active
        .batch_store
        .get_batch(0)
        .unwrap();
    let bin = stored
        .column_by_name("payload")
        .unwrap()
        .as_any()
        .downcast_ref::<arrow_array::BinaryArray>()
        .unwrap();
    assert_eq!(bin.value(0), one_mib_payload.as_slice());
    drop(zstd_rec);
    assert_eq!(zstd_ample.held(), 0);
}

#[tokio::test]
async fn test_read_only_recovery_multi_delta_dictionary_historical_retention() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut id_meta = HashMap::new();
    id_meta.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    let dict_type = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false).with_metadata(id_meta.clone()),
        Field::new("tag", dict_type.clone(), true),
    ]));
    let init_dict =
        arrow_array::DictionaryArray::<arrow_array::types::Int32Type>::from_iter(["init"]);
    let init_batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from(vec![0])), Arc::new(init_dict)],
    )
    .unwrap();
    let dataset = create_mem_wal_dataset(uri, schema.clone(), init_batch).await;
    let shard_id = Uuid::new_v4();
    let w = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .open()
        .await
        .unwrap();
    w.close().await.unwrap();

    // Build a single IPC WAL entry with 16 successive delta dictionary increments
    // (each adding a new 64 KiB string value), each followed by a RecordBatch
    // pinning that generation's concatenated dictionary!
    // Cumulative pinned historical dictionary bytes = (1 + 2 + ... + 16) * 64 KiB = 136 * 64 KiB = 8.5 MiB.
    let storage_schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![
            Field::new("id", DataType::Int64, false).with_metadata(id_meta),
            Field::new("tag", dict_type, true),
            Field::new("_tombstone", DataType::Boolean, false),
        ],
        HashMap::from([
            (WRITER_EPOCH_KEY.to_string(), "1".to_string()),
            (GENERATION_KEY.to_string(), "1".to_string()),
        ]),
    ));

    let mut ipc_bytes = Vec::new();
    {
        let opts = arrow_ipc::writer::IpcWriteOptions::default()
            .with_dictionary_handling(arrow_ipc::writer::DictionaryHandling::Delta);
        let mut sw =
            StreamWriter::try_new_with_options(&mut ipc_bytes, &storage_schema, opts).unwrap();
        let mut all_values: Vec<String> = Vec::new();
        for step in 0..16usize {
            all_values.push(format!("{:02}_{}", step, "x".repeat(64 * 1024)));
            let keys = Int32Array::from(vec![step as i32]);
            let values = StringArray::from(all_values.clone());
            let dict = arrow_array::DictionaryArray::try_new(keys, Arc::new(values)).unwrap();
            let batch = RecordBatch::try_new(
                storage_schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vec![(step + 1) as i64])),
                    Arc::new(dict),
                    Arc::new(arrow_array::BooleanArray::from(vec![false])),
                ],
            )
            .unwrap();
            sw.write(&batch).unwrap();
        }
        sw.finish().unwrap();
    }

    let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
    let storage = dataset.storage(None).await.unwrap();
    let base_path = dataset.branch_location().path;
    let path = shard_wal_path(&base_path, &details.dir_id, &shard_id).join(wal_entry_filename(1));
    storage.put(&path, &ipc_bytes).await.unwrap();

    // Budget covering final concat (`2 * 16 * 64 KiB = 2 MiB`) + raw bytes (`~1 MiB`)
    // = 5 MiB MUST REJECT because historical batches[0..k] pin 8.5 MiB!
    let final_concat_only = TestExternalBudget::new(5 * 1024 * 1024);
    let err = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(
                    &final_concat_only,
                )))),
        )
        .await
        .err()
        .expect("16-delta historical dictionary retention must fail closed under final-concat-only budget");
    assert!(matches!(err, Error::Execution { .. }), "got {err:?}");
    assert_eq!(final_concat_only.held(), 0);

    // Ample budget succeeds and retains all 16 distinct rows.
    let ample = TestExternalBudget::new(32 * 1024 * 1024);
    let rec = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ample)))),
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        rec.in_memory
            .as_ref()
            .unwrap()
            .active
            .batch_store
            .total_rows(),
        16
    );
    assert!(
        ample.peak() > 8 * 1024 * 1024,
        "peak external reservation ({}) must reflect cumulative historical dictionary retention",
        ample.peak()
    );
    drop(rec);
    assert_eq!(ample.held(), 0);
}

#[tokio::test]
async fn test_read_only_recovery_metadata_heavy_wal_entry_eos_to_conformation_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let dataset =
        create_mem_wal_dataset(uri, schema.clone(), id_name_batch(&schema, &[(1, "base")])).await;
    let shard_id = Uuid::new_v4();
    let w = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .open()
        .await
        .unwrap();
    w.close().await.unwrap();

    // 1-row tiny WAL entry carrying >= 512 KiB of caller schema metadata.
    let mut id_meta = HashMap::new();
    id_meta.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    let heavy_meta_val = "m".repeat(512 * 1024);
    let heavy_schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![
            Field::new("id", DataType::Int64, false).with_metadata(id_meta),
            Field::new("name", DataType::Utf8, true),
            Field::new("_tombstone", DataType::Boolean, false),
        ],
        HashMap::from([("caller_heavy_meta".to_string(), heavy_meta_val)]),
    ));
    let tiny_batch = RecordBatch::try_new(
        heavy_schema,
        vec![
            Arc::new(Int64Array::from(vec![2])),
            Arc::new(StringArray::from(vec!["tiny"])),
            Arc::new(arrow_array::BooleanArray::from(vec![false])),
        ],
    )
    .unwrap();
    write_raw_wal_entry(&dataset, shard_id, 1, 1, false, Some(1), &[tiny_batch]).await;

    let ext = TestExternalBudget::new(16 * 1024 * 1024);
    let rec = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ext)))),
        )
        .await
        .unwrap()
        .unwrap();

    // Inspect reservation event trace: after EOS shrink (when raw bytes drop),
    // `held` MUST remain >= 512 KiB through lazy `WriterSchema` & `MemTable`
    // creation, and only drop below 512 KiB AFTER conformation rebinds the batch
    // to `storage_schema` and drops `logical_schema`!
    let events = ext.events();
    let first_below_512k_after_peak = events
        .iter()
        .enumerate()
        .skip_while(|&(_, &(_, h))| h < 512 * 1024)
        .find(|&(_, &(_, h))| h < 512 * 1024);
    assert!(
        first_below_512k_after_peak.is_some(),
        "logical_schema charge must drop after conformation rebinds to storage_schema: {events:?}"
    );
    let drop_idx = first_below_512k_after_peak.unwrap().0;
    // There MUST be at least one `+` growth (lazy WriterSchema / MemTable shell)
    // AFTER the first `-` EOS shrink while held is still >= 512 KiB!
    let eos_shrink_idx = events[..drop_idx]
        .iter()
        .position(|&(op, h)| op == '-' && h >= 512 * 1024)
        .expect("EOS reconciliation must shrink raw bytes while keeping >= 512 KiB logical_schema charged");
    assert!(
        events[eos_shrink_idx + 1..drop_idx]
            .iter()
            .any(|&(op, h)| op == '+' && h >= 512 * 1024),
        "lazy WriterSchema / MemTable creation must run while logical_schema (>= 512 KiB) is still charged"
    );
    assert!(
        rec.charged_bytes() < 256 * 1024,
        "after identity rebinding drops per-entry heavy logical_schema, charged_bytes ({}) must be small",
        rec.charged_bytes()
    );
    drop(rec);
    assert_eq!(ext.held(), 0);
}

#[tokio::test]
async fn test_read_only_recovery_heavy_wide_and_blob_v2_dataset_schema_admission() {
    // Subcase A: Small old WAL entry + >= 512 KiB metadata-heavy current dataset schema
    // across 2 generations (verifying `lance_schema` release on freeze_active / into_in_memory)
    // and multi-shard sibling drop ordering.
    {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let heavy_ds_schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![
                Field::new("id", DataType::Int64, false).with_metadata(id_meta),
                Field::new("name", DataType::Utf8, true),
            ],
            HashMap::from([("dataset_heavy_meta".to_string(), "d".repeat(512 * 1024))]),
        ));
        let dataset = create_mem_wal_dataset(
            uri,
            heavy_ds_schema.clone(),
            id_name_batch(&heavy_ds_schema, &[(1, "base")]),
        )
        .await;
        let shard_1 = Uuid::new_v4();
        let shard_2 = Uuid::new_v4();
        for sid in [shard_1, shard_2] {
            let w = dataset
                .mem_wal_writer_builder(sid)
                .with_durable_write(true)
                .open()
                .await
                .unwrap();
            w.close().await.unwrap();
            write_raw_wal_entry(
                &dataset,
                sid,
                1,
                1,
                false,
                Some(1),
                &[storage_batch(&[(10, "gen1", false)])],
            )
            .await;
            write_raw_wal_entry(
                &dataset,
                sid,
                2,
                1,
                false,
                Some(2),
                &[storage_batch(&[(20, "gen2", false)])],
            )
            .await;
        }

        // Tight cap (1 MiB, well below 8 * 512 KiB construction peak) rejects BEFORE WriterSchema::try_new.
        let tight = TestExternalBudget::new(1024 * 1024);
        let err = dataset
            .recover_mem_wal_shard_read_only(
                shard_1,
                ReadOnlyRecoveryOptions::default()
                    .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                    .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&tight)))),
            )
            .await
            .err()
            .expect("heavy current dataset schema must reject before WriterSchema::try_new under tight cap");
        assert!(matches!(err, Error::Execution { .. }));
        assert_eq!(tight.held(), 0);

        // Multi-shard ample budget: both shards succeed; dropping shard_1 before shard_2
        // still keeps shard_2's prepared + scan schemas charged, then dropping shard_2 -> 0.
        let ample = TestExternalBudget::new(32 * 1024 * 1024);
        let mut recs = dataset
            .recover_mem_wal_shards_read_only(
                &[shard_1, shard_2],
                ReadOnlyRecoveryOptions::default()
                    .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                    .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ample)))),
            )
            .await
            .unwrap();
        assert_eq!(recs.len(), 2);
        // Each shard has 1 shared `prepared` (~512 KiB) + 2 generations' `scan_schema` (~2 * 512 KiB),
        // and NO discarded `lance_schema` charges remaining!
        for r in &recs {
            assert!(r.charged_bytes() >= 3 * 512 * 1024);
            assert!(
                r.charged_bytes() < 4 * 512 * 1024,
                "discarded MemTable lance_schema must be released on freeze_active/into_in_memory (charged={})",
                r.charged_bytes()
            );
        }
        assert_eq!(
            ample.held(),
            recs[0].charged_bytes() + recs[1].charged_bytes()
        );
        let first = recs.remove(0);
        let second_charged = recs[0].charged_bytes();
        drop(first);
        assert_eq!(
            ample.held(),
            second_charged,
            "dropping shard 1 first must leave shard 2 fully charged"
        );
        drop(recs);
        assert_eq!(ample.held(), 0);
    }

    // Subcase B: 512-column empty-metadata current dataset schema (`stamp_field_id`
    // expansion + wide null-array schema evolution pre-admission).
    {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let mut fields = vec![Field::new("id", DataType::Int64, false).with_metadata(id_meta)];
        let mut init_cols: Vec<arrow_array::ArrayRef> = vec![Arc::new(Int64Array::from(vec![1]))];
        for i in 0..511usize {
            fields.push(Field::new(format!("c{i}"), DataType::Int64, true));
            init_cols.push(Arc::new(Int64Array::from(vec![Some(i as i64)])));
        }
        let wide_schema = Arc::new(ArrowSchema::new(fields));
        let init_batch = RecordBatch::try_new(wide_schema.clone(), init_cols).unwrap();
        let dataset = create_mem_wal_dataset(uri, wide_schema, init_batch).await;
        let shard_id = Uuid::new_v4();
        let w = dataset
            .mem_wal_writer_builder(shard_id)
            .with_durable_write(true)
            .open()
            .await
            .unwrap();
        w.close().await.unwrap();

        // Small old WAL entry carrying only `id` (missing 511 nullable columns!).
        let old_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("_tombstone", DataType::Boolean, false),
        ]));
        let old_batch = RecordBatch::try_new(
            old_schema,
            vec![
                Arc::new(Int64Array::from(vec![2, 3, 4, 5])),
                Arc::new(arrow_array::BooleanArray::from(vec![false; 4])),
            ],
        )
        .unwrap();
        write_raw_wal_entry(&dataset, shard_id, 1, 1, false, Some(1), &[old_batch]).await;

        // Tight budget (256 KiB) rejects on `stamp_field_id` / wide schema pre-admission.
        let tight = TestExternalBudget::new(256 * 1024);
        let err = dataset
            .recover_mem_wal_shard_read_only(
                shard_id,
                ReadOnlyRecoveryOptions::default()
                    .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                    .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&tight)))),
            )
            .await
            .err()
            .expect("512-col wide schema must reject under 256 KiB budget");
        assert!(matches!(err, Error::Execution { .. }));
        assert_eq!(tight.held(), 0);

        // Ample budget succeeds and retains full metadata/array-object floor above resident_bytes().
        let ample = TestExternalBudget::new(32 * 1024 * 1024);
        let rec = dataset
            .recover_mem_wal_shard_read_only(
                shard_id,
                ReadOnlyRecoveryOptions::default()
                    .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                    .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ample)))),
            )
            .await
            .unwrap()
            .unwrap();
        assert!(
            rec.charged_bytes() > rec.resident_bytes() + 64 * 1024,
            "512-col external charged_bytes ({}) must reflect wide metadata/array-object floor over resident_bytes ({})",
            rec.charged_bytes(),
            rec.resident_bytes()
        );
        drop(rec);
        assert_eq!(ample.held(), 0);
    }

    // Subcase C: Blob v2 current dataset schema (2->6 child expansion pre-admission).
    {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let blob_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            blob_field_with_options("blob", true, BlobFieldOptions::default()),
        ]));
        let mut bb = BlobArrayBuilder::new(1);
        bb.push_bytes(b"hello").unwrap();
        let init_batch = RecordBatch::try_new(
            blob_schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1])), bb.finish().unwrap()],
        )
        .unwrap();
        let dataset = create_mem_wal_dataset(uri, blob_schema, init_batch).await;
        let shard_id = Uuid::new_v4();
        let w = dataset
            .mem_wal_writer_builder(shard_id)
            .with_durable_write(true)
            .open()
            .await
            .unwrap();
        w.close().await.unwrap();

        let old_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("_tombstone", DataType::Boolean, false),
        ]));
        let old_batch = RecordBatch::try_new(
            old_schema,
            vec![
                Arc::new(Int32Array::from(vec![2])),
                Arc::new(arrow_array::BooleanArray::from(vec![false])),
            ],
        )
        .unwrap();
        write_raw_wal_entry(&dataset, shard_id, 1, 1, false, Some(1), &[old_batch]).await;

        let ample = TestExternalBudget::new(8 * 1024 * 1024);
        let rec = dataset
            .recover_mem_wal_shard_read_only(
                shard_id,
                ReadOnlyRecoveryOptions::default()
                    .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                    .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ample)))),
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ample.held(), rec.charged_bytes());
        drop(rec);
        assert_eq!(ample.held(), 0);
    }
}

#[tokio::test]
async fn test_read_only_recovery_512_row_composite_pk_and_superseded_log_growth_estimator() {
    // 1. 512-row composite string PK (`(id, key)`) rejected under tight 1.1 MiB external
    //    budget BEFORE `encode_pk_batch` allocates, and succeeds under ample budget.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut pk1_meta = HashMap::new();
    pk1_meta.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    pk1_meta.insert(
        "lance-schema:unenforced-primary-key:position".to_string(),
        "1".to_string(),
    );
    let mut pk2_meta = HashMap::new();
    pk2_meta.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    pk2_meta.insert(
        "lance-schema:unenforced-primary-key:position".to_string(),
        "2".to_string(),
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Utf8, false).with_metadata(pk1_meta.clone()),
        Field::new("key", DataType::Utf8, false).with_metadata(pk2_meta.clone()),
        Field::new("val", DataType::Int64, true),
    ]));
    let init_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["init_id"])),
            Arc::new(StringArray::from(vec!["init_key"])),
            Arc::new(Int64Array::from(vec![0])),
        ],
    )
    .unwrap();
    let dataset = create_mem_wal_dataset(uri, schema, init_batch).await;
    let shard_id = Uuid::new_v4();
    let w = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .open()
        .await
        .unwrap();
    w.close().await.unwrap();

    // 512 rows with 512-byte `id` + 512-byte `key` composite PK -> ~512 KiB batch,
    // whose Phase A `encode_pk_batch` + Phase B arena + spilled Heap keys exceed 1.1 MiB!
    let storage_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Utf8, false).with_metadata(pk1_meta),
        Field::new("key", DataType::Utf8, false).with_metadata(pk2_meta),
        Field::new("val", DataType::Int64, true),
        Field::new("_tombstone", DataType::Boolean, false),
    ]));
    let ids: Vec<String> = (0..512)
        .map(|i| format!("id_{i:04}_{}", "a".repeat(500)))
        .collect();
    let keys: Vec<String> = (0..512)
        .map(|i| format!("key_{i:04}_{}", "b".repeat(500)))
        .collect();
    let vals: Vec<i64> = (0..512).collect();
    let composite_batch = RecordBatch::try_new(
        storage_schema,
        vec![
            Arc::new(StringArray::from(ids)),
            Arc::new(StringArray::from(keys)),
            Arc::new(Int64Array::from(vals)),
            Arc::new(arrow_array::BooleanArray::from(vec![false; 512])),
        ],
    )
    .unwrap();
    write_raw_wal_entry(&dataset, shard_id, 1, 1, false, Some(1), &[composite_batch]).await;

    let tight_1_1_mib = TestExternalBudget::new(1126 * 1024);
    let err = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(
                    &tight_1_1_mib,
                )))),
        )
        .await
        .err()
        .expect("512-row composite string PK must fail closed under 1.1 MiB external budget");
    assert!(matches!(err, Error::Execution { .. }), "got {err:?}");
    assert_eq!(tight_1_1_mib.held(), 0);

    let ample = TestExternalBudget::new(16 * 1024 * 1024);
    let rec = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ample)))),
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        rec.in_memory
            .as_ref()
            .unwrap()
            .active
            .batch_store
            .total_rows(),
        512
    );
    drop(rec);
    assert_eq!(ample.held(), 0);

    // 2. Direct unit verification of `SupersededLog::estimate_growth_bytes` across
    //    `INLINE_ROW_LIMIT = 4,194,304` crossing and independent inline/overflow state.
    let log = crate::dataset::mem_wal::index::SupersededLog::new();
    // Populate ONLY overflow (row_pos >= 4,194,304) without touching inline_chunks:
    // inline_chunks must STILL be detected as uninitialized!
    log.record(4_194_304, 4_194_305);
    let est_inline_still_uninit = log.estimate_growth_bytes(0, 100);
    // Uninitialized inline directory (1024 * 16 = 16 KiB) + 1 chunk (4096 * 4 = 16 KiB) = 32 KiB.
    assert!(
        est_inline_still_uninit >= 32 * 1024,
        "populated overflow must not mask uninitialized inline_chunks directory + chunk (got {est_inline_still_uninit})"
    );
    // Batch starting below INLINE_ROW_LIMIT (4,194,300) with 20 rows crosses into
    // overflow (16 rows >= 4,194,304) and must budget overflow HashMap growth!
    let log_cross = crate::dataset::mem_wal::index::SupersededLog::new();
    let est_cross = log_cross.estimate_growth_bytes(4_194_300, 20);
    let est_below = log_cross.estimate_growth_bytes(4_194_200, 20);
    assert!(
        est_cross > est_below,
        "batch crossing INLINE_ROW_LIMIT must account for overflow HashMap growth (cross={est_cross} <= below={est_below})"
    );
}

#[tokio::test]
async fn test_read_only_recovery_pk_only_mixed_narrow_dict_no_synthetic_rotation() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut id_meta = HashMap::new();
    id_meta.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    // Int8 dictionary key has a strict 128-value single-fragment DictionaryValueBudget cap.
    let dict_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false).with_metadata(id_meta.clone()),
        Field::new("cat", dict_type.clone(), true),
    ]));
    let init_dict =
        arrow_array::DictionaryArray::<arrow_array::types::Int8Type>::from_iter(["init"]);
    let init_batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from(vec![0])), Arc::new(init_dict)],
    )
    .unwrap();
    let dataset = create_mem_wal_dataset(uri, schema, init_batch).await;
    let shard_id = Uuid::new_v4();
    let w = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .open()
        .await
        .unwrap();
    w.close().await.unwrap();

    let storage_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false).with_metadata(id_meta),
        Field::new("cat", dict_type, true),
        Field::new("_tombstone", DataType::Boolean, false),
    ]));
    let make_dict_batch = |id_start: i64, prefix: &str, count: usize| -> RecordBatch {
        let vals: Vec<String> = (0..count).map(|i| format!("{prefix}_{i}")).collect();
        let keys = arrow_array::Int8Array::from_iter_values(0..count as i8);
        let dict =
            arrow_array::DictionaryArray::try_new(keys, Arc::new(StringArray::from(vals))).unwrap();
        RecordBatch::try_new(
            storage_schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(
                    id_start..id_start + count as i64,
                )),
                Arc::new(dict),
                Arc::new(arrow_array::BooleanArray::from(vec![false; count])),
            ],
        )
        .unwrap()
    };

    // Two unstamped narrow-dict entries (100 + 100 = 200 distinct values > 128 Int8 cap!)
    // followed by a stamped entry at base_generation = 1.
    write_raw_wal_entry(
        &dataset,
        shard_id,
        1,
        1,
        false,
        None,
        &[make_dict_batch(1, "a", 100)],
    )
    .await;
    write_raw_wal_entry(
        &dataset,
        shard_id,
        2,
        1,
        false,
        None,
        &[make_dict_batch(101, "b", 100)],
    )
    .await;
    write_raw_wal_entry(
        &dataset,
        shard_id,
        3,
        1,
        false,
        Some(1),
        &[make_dict_batch(201, "c", 10)],
    )
    .await;

    let ext = TestExternalBudget::new(16 * 1024 * 1024);
    let rec = dataset
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ext)))),
        )
        .await
        .unwrap()
        .unwrap();
    let mem = rec.in_memory.as_ref().unwrap();
    assert!(
        mem.frozen.is_empty(),
        "PrimaryKeyOnly must disable DictionaryValueBudget and never trigger synthetic rotation"
    );
    assert_eq!(mem.active.generation, 1);
    assert_eq!(mem.active.batch_store.total_rows(), 210);
    drop(rec);
    assert_eq!(ext.held(), 0);
}

#[tokio::test]
async fn test_read_only_recovery_manifest_version_bump_triggers_coherence_retry() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = pk_id_name_schema();
    let dataset =
        create_mem_wal_dataset(uri, schema.clone(), id_name_batch(&schema, &[(1, "base")])).await;
    let shard_id = Uuid::new_v4();

    // Flush gen 1 into an SSTable so manifest has an SSTable entry to trim, then write
    // unflushed WAL entry at replay_after + 1.
    let w = dataset
        .mem_wal_writer_builder(shard_id)
        .with_durable_write(true)
        .with_max_wal_flush_interval(Duration::from_millis(5))
        .open()
        .await
        .unwrap();
    w.put(vec![id_name_batch(&schema, &[(2, "flushed")])])
        .await
        .unwrap();
    w.close().await.unwrap();

    let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
    let storage = dataset.storage(None).await.unwrap();
    let base_path = dataset.branch_location().path;
    let manifest_store =
        ShardManifestStore::new(storage.clone(), &base_path, &details.dir_id, shard_id, 16);
    let m1 = manifest_store.latest().await.unwrap().unwrap();
    let wal_pos = m1.replay_after_wal_entry_position + 1;
    write_raw_wal_entry(
        &dataset,
        shard_id,
        wal_pos,
        m1.writer_epoch,
        false,
        Some(m1.current_generation),
        &[storage_batch(&[(3, "unflushed", false)])],
    )
    .await;

    // Hook fires on the first WAL read and publishes a compaction-trim manifest
    // with `version = m1.version + 1` while leaving `(writer_epoch, replay_after,
    // current_generation)` IDENTICAL!
    #[derive(Debug)]
    struct VersionBumpTrigger {
        fired: AtomicBool,
        manifest_store: ShardManifestStore,
        m1: lance_index::mem_wal::ShardManifest,
    }
    #[derive(Debug)]
    struct VersionBumpStore {
        inner: Arc<dyn StorageBackend>,
        trigger: Arc<VersionBumpTrigger>,
    }
    impl fmt::Display for VersionBumpStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("version_bump_store")
        }
    }
    #[async_trait::async_trait]
    impl StorageBackend for VersionBumpStore {
        async fn put_opts(
            &self,
            location: &ObjectPath,
            payload: PutPayload,
            opts: PutOptions,
        ) -> storage::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &ObjectPath,
            opts: PutMultipartOptions,
        ) -> storage::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> storage::Result<GetResult> {
            if location.as_ref().contains("/wal/")
                && !self.trigger.fired.swap(true, Ordering::SeqCst)
            {
                let epoch = self.trigger.m1.writer_epoch;
                self.trigger
                    .manifest_store
                    .commit_update(epoch, |cur| {
                        let mut trimmed = cur.clone();
                        trimmed.version = cur.version + 1;
                        trimmed.sstables.clear();
                        trimmed
                    })
                    .await
                    .unwrap();
            }
            self.inner.get_opts(location, options).await
        }
        fn delete_stream(
            &self,
            locations: BoxStream<'static, storage::Result<ObjectPath>>,
        ) -> BoxStream<'static, storage::Result<ObjectPath>> {
            self.inner.delete_stream(locations)
        }
        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> BoxStream<'static, storage::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }
        fn list_with_offset(
            &self,
            prefix: Option<&ObjectPath>,
            offset: &ObjectPath,
        ) -> BoxStream<'static, storage::Result<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> storage::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> storage::Result<PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }
        async fn get_ranges(
            &self,
            location: &ObjectPath,
            ranges: &[std::ops::Range<u64>],
        ) -> storage::Result<Vec<bytes::Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }
        async fn copy_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            opts: CopyOptions,
        ) -> storage::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
        async fn rename_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            opts: RenameOptions,
        ) -> storage::Result<()> {
            self.inner.rename_opts(from, to, opts).await
        }
    }
    #[derive(Debug)]
    struct VersionBumpWrapper(Arc<VersionBumpTrigger>);
    impl BackendWrapper for VersionBumpWrapper {
        fn wrap(&self, _prefix: &str, inner: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
            Arc::new(VersionBumpStore {
                inner,
                trigger: Arc::clone(&self.0),
            })
        }
    }

    let trigger = Arc::new(VersionBumpTrigger {
        fired: AtomicBool::new(false),
        manifest_store,
        m1: m1.clone(),
    });
    let hooked_ds = DatasetBuilder::from_uri(uri)
        .with_read_params(ReadParams {
            store_params: Some(StorageParams {
                backend_wrappers: vec![Arc::new(VersionBumpWrapper(Arc::clone(&trigger)))],
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();

    let ext = TestExternalBudget::new(16 * 1024 * 1024);
    let rec = hooked_ds
        .recover_mem_wal_shard_read_only(
            shard_id,
            ReadOnlyRecoveryOptions::default()
                .with_index_mode(ReadOnlyIndexMode::PrimaryKeyOnly)
                .with_memory_budget(Arc::new(TestExternalBudgetHandle(Arc::clone(&ext)))),
        )
        .await
        .unwrap()
        .unwrap();
    assert!(trigger.fired.load(Ordering::SeqCst));
    assert_eq!(
        rec.manifest.version,
        m1.version + 1,
        "manifest.version bump must trigger coherence retry and return the newer trimmed manifest"
    );
    assert!(rec.manifest.sstables.is_empty());
    assert_eq!(rec.next_wal_position, wal_pos + 1);
    assert_eq!(ext.held(), rec.charged_bytes());
    drop(rec);
    assert_eq!(ext.held(), 0);
}
