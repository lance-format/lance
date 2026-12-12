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
    SharedMemoryBudget, memtable_ref_accounted_bytes, recover_shard_read_only,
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
    DatasetMemWalExt, InitializeMemWalBuilder, LsmScanner, ReadOnlyRecoveryOptions,
    ReadOnlyShardRecovery, ShardSnapshot,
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
    let tight_budget = SharedMemoryBudget::new(full_bytes - 1);
    let schema_cell = tokio::sync::OnceCell::new();
    let err = recover_shard_read_only(
        &dataset,
        &details,
        dataset.storage(None).await.unwrap(),
        dataset.branch_location().path,
        shard_id,
        &cfg,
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
    let upfront_budget = SharedMemoryBudget::new(pre_floor + 1024);
    let err_upfront = recover_shard_read_only(
        &dataset,
        &details,
        dataset.storage(None).await.unwrap(),
        dataset.branch_location().path,
        shard_id,
        &cfg,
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
    let budget = SharedMemoryBudget::new(limit);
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
    let budget_b = SharedMemoryBudget::new(16 * 1024 * 1024);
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

    let budget_c = SharedMemoryBudget::new(16 * 1024 * 1024);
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
            &ds_c, &details_c, storage_c, base_c, shard_a, &cfg_c_a, 0, budget_c_a, &cell,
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
            &ds_b, &details_b, storage_b, base_b, shard_b, &cfg_c_b, 0, budget_c_b, &cell,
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
    let budget_d = SharedMemoryBudget::new(16 * 1024 * 1024);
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
    let budget = SharedMemoryBudget::new(64 * 1024 * 1024);
    let cell = tokio::sync::OnceCell::new();

    let (rec, lease) = recover_shard_read_only(
        &dataset,
        &details,
        dataset.storage(None).await.unwrap(),
        dataset.branch_location().path,
        shard_id,
        &cfg,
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
    let budget = SharedMemoryBudget::new(limit);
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
            &ds_a, &details_a, storage_a, base_a, shard_a, &cfg_a, 0, budget_a, &cell,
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
            &ds_b, &details_b, storage_b, base_b, shard_b, &cfg_b, 0, budget_b, &cell,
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
