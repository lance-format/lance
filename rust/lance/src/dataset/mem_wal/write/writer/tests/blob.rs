// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Blob v2 payload preparation and replay through writer state.

use super::super::*;
use crate::Dataset;
use crate::blob::blob_v2_layout;
use crate::dataset::mem_wal::scanner::{SsTableCache, sstable_dataset_builder};
use crate::dataset::mem_wal::test_util::failing_memory_store;
use crate::dataset::mem_wal::util::{MEM_WAL_BLOB_BASE_ID, shard_base_path};
use crate::dataset::mem_wal::wal::WalTailer;
use crate::dataset::mem_wal::write::test_support::*;
use arrow_array::types::Int8Type;
use arrow_array::{
    Array, ArrayRef, DictionaryArray, Float32Array, StringArray, StructArray, UInt8Array,
    UInt32Array,
};
use lance_arrow::FixedSizeListArrayExt;
use lance_core::datatypes::{BlobKind, BlobV2Layout};
use rstest::rstest;

#[tokio::test]
async fn test_batch_limit_preserves_blob_writer() {
    let (store, base_path, base_uri, _temp) = create_local_store().await;
    // A payload above the dedicated threshold writes a sidecar during preparation.
    let batch = create_blob_v2_batch(0, &[BlobTestValue::Bytes(vec![7; 9])]);
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri,
        ShardWriterConfig {
            max_memtable_batches: 2,
            max_wal_buffer_size: 1,
            ..Default::default()
        },
        batch.schema(),
        vec![],
    )
    .await
    .unwrap();

    let error = writer
        .put_no_wait(vec![batch.clone(); 3])
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("3 batches"));
    assert!(error.to_string().contains("max_memtable_batches=2"));
    assert!(blob_sidecars(&store, &base_path).await.is_empty());

    writer.put(vec![batch]).await.unwrap();
    let generation = writer.memtable_stats().await.unwrap().generation;
    let error = writer
        .delete_no_wait(vec![id_only_keys(&[0]); 3])
        .await
        .unwrap_err();
    assert!(error.to_string().contains("max_memtable_batches=2"));
    assert_eq!(
        writer.memtable_stats().await.unwrap().generation,
        generation
    );
    writer.close().await.unwrap();
}

#[tokio::test]
async fn test_dictionary_capacity_rejection_preserves_shared_blob_pack() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let shard_id = Uuid::new_v4();
    let batch = |start, dictionary_start, payload: &[u8]| {
        let blobs = (0..100)
            .map(|_| BlobTestValue::Bytes(payload.to_vec()))
            .collect::<Vec<_>>();
        let batch = create_blob_v2_batch(start, &blobs);
        let values = (dictionary_start..dictionary_start + 100)
            .map(|i| format!("v{i}"))
            .collect::<Vec<_>>();
        let names = values
            .iter()
            .map(String::as_str)
            .collect::<DictionaryArray<Int8Type>>();
        let schema = batch.schema();
        let mut fields = schema.fields().iter().cloned().collect::<Vec<_>>();
        fields.push(Arc::new(arrow_schema::Field::new(
            "name",
            names.data_type().clone(),
            true,
        )));
        let mut columns = batch.columns().to_vec();
        columns.push(Arc::new(names) as ArrayRef);
        RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns).unwrap()
    };
    let first = batch(0, 0, b"first");
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri,
        ShardWriterConfig {
            shard_id,
            durable_write: true,
            max_wal_buffer_size: usize::MAX,
            max_wal_flush_interval: Some(Duration::from_secs(60)),
            ..Default::default()
        },
        first.schema(),
        vec![],
    )
    .await
    .unwrap();
    let (_, first_watcher) = writer.put_no_wait(vec![first]).await.unwrap();
    let error = writer
        .put_no_wait(vec![batch(100, 100, b"reject")])
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("capacity of 128"));
    // A capacity error must neither abandon the earlier pack nor poison the writer.
    let (_, second_watcher) = writer
        .put_no_wait(vec![batch(100, 0, b"later")])
        .await
        .unwrap();
    let fence = writer.force_freeze_active().await.unwrap();
    first_watcher.unwrap().wait().await.unwrap();
    second_watcher.unwrap().wait().await.unwrap();
    fence.wait().await.unwrap();

    let entry = WalTailer::new(store.clone(), base_path.clone(), "", shard_id)
        .read_entry(1)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(entry.batches.len(), 2);
    let sidecars = blob_sidecars(store.as_ref(), &base_path).await;
    assert_eq!(sidecars.len(), 1);
    let payload = store
        .read_object(&sidecars[0])
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(
        payload.as_ref(),
        [b"first".repeat(100), b"later".repeat(100)].concat()
    );
    writer.close().await.unwrap();
}

#[tokio::test]
async fn test_durable_blob_puts_share_pack_until_wal_flush() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let shard_id = Uuid::new_v4();
    let first = create_blob_v2_batch(0, &[BlobTestValue::Bytes(b"first".to_vec())]);
    let second = create_blob_v2_batch(1, &[BlobTestValue::Bytes(b"later".to_vec())]);
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri,
        ShardWriterConfig {
            shard_id,
            durable_write: true,
            max_wal_buffer_size: usize::MAX,
            max_wal_flush_interval: Some(Duration::from_secs(60)),
            ..Default::default()
        },
        first.schema(),
        vec![],
    )
    .await
    .unwrap();

    let (_, first_watcher) = writer.put_no_wait(vec![first]).await.unwrap();
    let (_, second_watcher) = writer.put_no_wait(vec![second]).await.unwrap();
    let fence = writer.force_freeze_active().await.unwrap();

    let mut first_watcher = first_watcher.unwrap();
    let mut second_watcher = second_watcher.unwrap();
    first_watcher.wait().await.unwrap();
    second_watcher.wait().await.unwrap();
    fence.wait().await.unwrap();

    let tailer = WalTailer::new(store.clone(), base_path.clone(), "", shard_id);
    let entry = tailer.read_entry(1).await.unwrap().unwrap();
    assert_eq!(entry.batches.len(), 2);
    assert!(tailer.read_entry(2).await.unwrap().is_none());

    let sidecars = blob_sidecars(store.as_ref(), &base_path).await;
    assert_eq!(sidecars.len(), 1, "both puts must share one packed object");
    let payload = store
        .read_object(&sidecars[0])
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(payload.as_ref(), b"firstlater");

    writer.close().await.unwrap();
}

#[tokio::test]
async fn test_failed_shared_blob_pack_cannot_enter_wal() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let shard_id = Uuid::new_v4();
    let batch = create_blob_v2_batch(0, &[BlobTestValue::Bytes(b"first".to_vec())]);
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri,
        ShardWriterConfig {
            shard_id,
            durable_write: true,
            max_wal_buffer_size: usize::MAX,
            max_wal_flush_interval: Some(Duration::from_secs(60)),
            ..Default::default()
        },
        batch.schema(),
        vec![],
    )
    .await
    .unwrap();

    let (_, watcher) = writer.put_no_wait(vec![batch]).await.unwrap();
    let batch_store = match &writer.mode {
        WriterMode::MemTable { state, .. } => state.read().await.memtable.batch_store(),
        WriterMode::WalOnly { .. } => unreachable!(),
    };
    batch_store
        .fail_blob_pack(&Error::io("injected shared-pack failure"))
        .await;

    let error = writer
        .wal_flusher
        .flush(&WalFlushSource::BatchStore { batch_store }, 1)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("terminally failed Blob v2 pack"));

    let mut watcher = watcher.unwrap();
    assert!(watcher.wait().await.is_err());
    let tailer = WalTailer::new(store, base_path, "", shard_id);
    assert!(tailer.read_entry(1).await.unwrap().is_none());
}

#[tokio::test]
async fn test_failed_shared_blob_pack_retry_cannot_enter_wal() {
    let (store, base_path, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let batch = create_blob_v2_batch(0, &[BlobTestValue::Bytes(b"first".to_vec())]);
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        "memory://".to_string(),
        ShardWriterConfig {
            shard_id,
            durable_write: true,
            max_wal_buffer_size: usize::MAX,
            max_wal_flush_interval: Some(Duration::from_secs(60)),
            ..Default::default()
        },
        batch.schema(),
        vec![],
    )
    .await
    .unwrap();

    let (_, watcher) = writer.put_no_wait(vec![batch]).await.unwrap();
    let batch_store = match &writer.mode {
        WriterMode::MemTable { state, .. } => state.read().await.memtable.batch_store(),
        WriterMode::WalOnly { .. } => unreachable!(),
    };
    let source = WalFlushSource::BatchStore {
        batch_store: batch_store.clone(),
    };
    controls.fail_blob_puts(1);
    let first_error = writer.wal_flusher.flush(&source, 1).await.unwrap_err();
    assert!(
        first_error
            .to_string()
            .contains("failed to finalize Blob v2 pack")
    );
    assert!(writer.wal_flusher.check_poisoned().is_err());
    assert!(watcher.unwrap().wait().await.is_err());

    assert!(writer.wal_flusher.flush(&source, 1).await.is_err());
    assert!(
        WalTailer::new(store.clone(), base_path.clone(), "", shard_id)
            .read_entry(1)
            .await
            .unwrap()
            .is_none()
    );
    assert!(blob_sidecars(store.as_ref(), &base_path).await.is_empty());
}

#[tokio::test]
async fn test_cancelled_shared_blob_pack_rollover_cannot_ack_missing_payload() {
    let (store, base_path, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let with_small_pack = |batch: RecordBatch| {
        let schema = batch.schema();
        let fields = schema
            .fields()
            .iter()
            .map(|field| {
                let mut field = field.as_ref().clone();
                if field.name() == "blob" {
                    let mut metadata = field.metadata().clone();
                    metadata.insert(
                        lance_arrow::BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY.to_string(),
                        "8".to_string(),
                    );
                    field = field.with_metadata(metadata);
                }
                field
            })
            .collect::<Vec<_>>();
        RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), batch.columns().to_vec()).unwrap()
    };
    let first = with_small_pack(create_blob_v2_batch(
        0,
        &[BlobTestValue::Bytes(b"first".to_vec())],
    ));
    let second = with_small_pack(create_blob_v2_batch(
        1,
        &[BlobTestValue::Bytes(b"later".to_vec())],
    ));
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        "memory://".to_string(),
        ShardWriterConfig {
            shard_id,
            durable_write: true,
            max_wal_buffer_size: usize::MAX,
            max_wal_flush_interval: Some(Duration::from_secs(60)),
            ..Default::default()
        },
        first.schema(),
        vec![],
    )
    .await
    .unwrap();

    let (_, first_watcher) = writer.put_no_wait(vec![first]).await.unwrap();
    controls.set_block_blob_puts(true);
    let cancelled =
        tokio::time::timeout(Duration::from_millis(50), writer.put_no_wait(vec![second])).await;
    assert!(cancelled.is_err());
    assert_eq!(controls.blob_attempts(), 1);
    controls.set_block_blob_puts(false);

    let batch_store = match &writer.mode {
        WriterMode::MemTable { state, .. } => state.read().await.memtable.batch_store(),
        WriterMode::WalOnly { .. } => unreachable!(),
    };
    let error = writer
        .wal_flusher
        .flush(
            &WalFlushSource::BatchStore {
                batch_store: batch_store.clone(),
            },
            1,
        )
        .await
        .unwrap_err();
    assert!(error.to_string().contains("terminally failed Blob v2 pack"));
    assert!(first_watcher.unwrap().wait().await.is_err());
    assert!(
        WalTailer::new(store.clone(), base_path.clone(), "", shard_id)
            .read_entry(1)
            .await
            .unwrap()
            .is_none()
    );
    assert!(blob_sidecars(store.as_ref(), &base_path).await.is_empty());
}

#[tokio::test]
async fn test_failed_shared_blob_pack_prepare_poisons_writer() {
    let (store, base_path, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let first = create_blob_v2_batch(0, &[BlobTestValue::Bytes(b"first".to_vec())]);
    // Above the test fixture's dedicated threshold so preprocessing uploads a
    // blob object immediately while the shared pack is open.
    let failing = create_blob_v2_batch(1, &[BlobTestValue::Bytes(vec![7; 9])]);
    let after_recovery = create_blob_v2_batch(2, &[BlobTestValue::Bytes(b"after".to_vec())]);
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        "memory://".to_string(),
        ShardWriterConfig {
            shard_id,
            durable_write: true,
            max_wal_buffer_size: usize::MAX,
            max_wal_flush_interval: Some(Duration::from_secs(60)),
            ..Default::default()
        },
        first.schema(),
        vec![],
    )
    .await
    .unwrap();

    let (_, first_watcher) = writer.put_no_wait(vec![first]).await.unwrap();
    controls.fail_blob_puts(1);
    let error = writer.put_no_wait(vec![failing]).await.unwrap_err();
    assert_eq!(
        error.fence_reason(),
        Some(lance_core::FenceReason::PersistenceFailure),
        "expected PersistenceFailure fence reason, got: {error}"
    );
    assert!(
        error.to_string().contains("abandoning the shared pack"),
        "unexpected error: {error}"
    );

    let poisoned = writer.wal_flusher.check_poisoned().unwrap_err();
    assert_eq!(
        poisoned.fence_reason(),
        Some(lance_core::FenceReason::PersistenceFailure),
        "expected poisoned flusher to preserve PersistenceFailure, got: {poisoned}"
    );

    let watcher_err = first_watcher.unwrap().wait().await.unwrap_err();
    assert_eq!(
        watcher_err.fence_reason(),
        Some(lance_core::FenceReason::PersistenceFailure),
        "expected earlier watcher to observe PersistenceFailure, got: {watcher_err}"
    );

    // Even after object-store writes recover, subsequent writes must see a
    // typed PersistenceFailure poison rather than an untyped I/O error.
    let followup_err = writer.put_no_wait(vec![after_recovery]).await.unwrap_err();
    assert_eq!(
        followup_err.fence_reason(),
        Some(lance_core::FenceReason::PersistenceFailure),
        "expected follow-up write to see PersistenceFailure, got: {followup_err}"
    );
    assert!(
        followup_err.to_string().matches("Writer fenced").count() <= 1,
        "poison message should not double-nest 'Writer fenced': {followup_err}"
    );

    // Finalizing the abandoned pack (the WAL flush / close path) must also
    // surface a single-nested PersistenceFailure error.
    let active_store = writer
        .memtable_state_lock()
        .unwrap()
        .read()
        .await
        .memtable
        .batch_store();
    let finish_err = active_store.finish_blob_pack().await.unwrap_err();
    assert_eq!(
        finish_err.fence_reason(),
        Some(lance_core::FenceReason::PersistenceFailure),
        "expected finish_blob_pack to surface PersistenceFailure, got: {finish_err}"
    );
    assert_eq!(
        finish_err.to_string().matches("Writer fenced").count(),
        1,
        "finish_blob_pack should not double-nest 'Writer fenced': {finish_err}"
    );
}

#[test]
fn test_writer_poison_for_preserves_fence_reason_without_double_nesting() {
    use crate::dataset::mem_wal::wal::WalFlushFailure;

    // Untyped errors become PersistenceFailure; existing fenced errors preserve
    // their original FenceReason and inner message without double-nesting.
    let io_poison = writer_poison_for("ctx", &Error::io("disk full"));
    assert_eq!(
        io_poison.fence_reason(),
        Some(lance_core::FenceReason::PersistenceFailure)
    );
    assert_eq!(io_poison.to_string().matches("Writer fenced").count(), 1);

    let peer_err = Error::fenced_by_peer("epoch 2 claimed");
    let peer_poison = writer_poison_for("ctx", &peer_err);
    assert_eq!(
        peer_poison.fence_reason(),
        Some(lance_core::FenceReason::PeerClaimedEpoch)
    );
    assert_eq!(peer_poison.to_string().matches("Writer fenced").count(), 1);

    // Round-tripping through WalFlushFailure keeps `message` intact while
    // avoiding a duplicate `"Writer fenced"` prefix on `into_error()`.
    let flush_failure = WalFlushFailure::from_error(&io_poison);
    assert!(flush_failure.message.starts_with("Writer fenced"));
    let roundtripped = flush_failure.into_error();
    assert_eq!(
        roundtripped.fence_reason(),
        Some(lance_core::FenceReason::PersistenceFailure)
    );
    assert_eq!(
        roundtripped.to_string().matches("Writer fenced").count(),
        1,
        "WalFlushFailure round-trip double-nested 'Writer fenced': {roundtripped}"
    );

    let peer_roundtripped = WalFlushFailure::from_error(&peer_poison).into_error();
    assert_eq!(
        peer_roundtripped.fence_reason(),
        Some(lance_core::FenceReason::PeerClaimedEpoch)
    );
    assert_eq!(
        peer_roundtripped
            .to_string()
            .matches("Writer fenced")
            .count(),
        1,
        "WalFlushFailure round-trip double-nested 'Writer fenced': {peer_roundtripped}"
    );
}

/// A writer schema whose fields carry their ids, a blob's children
/// included: a blob write is accepted, and the flushed generation keeps the
/// ids the schema gives the blob's children, so it reads back as the same
/// columns. `replayed` drops the writer unclosed, as a crash would, so the
/// blob reaches the generation through WAL replay.
#[rstest]
#[case::non_durable(false, false)]
#[case::durable(true, false)]
#[case::replayed(true, true)]
#[tokio::test]
async fn test_blob_v2_keeps_field_ids_through_put_and_flush(
    #[case] durable_write: bool,
    #[case] replayed: bool,
) {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let batch = create_blob_v2_batch(
        0,
        &[
            BlobTestValue::Bytes(vec![7; 1024 * 1024]),
            BlobTestValue::Bytes(b"abc".to_vec()),
        ],
    );
    let with_ids = Schema::try_from(batch.schema().as_ref()).unwrap();
    let config = ShardWriterConfig {
        shard_id: Uuid::new_v4(),
        durable_write,
        ..Default::default()
    };
    let schema = Arc::new(crate::dataset::mem_wal::arrow_schema_with_field_ids(
        &with_ids,
    ));
    let open = || {
        ShardWriter::open(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            config.clone(),
            schema.clone(),
            vec![],
        )
    };
    let mut writer = open().await.unwrap();
    writer.put(vec![batch]).await.unwrap();
    if replayed {
        drop(writer);
        writer = open().await.unwrap();
        assert_eq!(writer.memtable_stats().await.unwrap().row_count, 2);
    }
    writer.close().await.unwrap();

    let manifest = ShardManifestStore::new(store.clone(), &base_path, "", config.shard_id, 2)
        .latest()
        .await
        .unwrap()
        .unwrap();
    let generation_uri = format!(
        "{}/_mem_wal/{}/{}",
        base_uri, config.shard_id, manifest.sstables[0].path
    );
    // Same-authority sibling managed bases reuse the SSTable's store config
    // automatically, so plain `Dataset::open` succeeds without base_store_params.
    let direct = Arc::new(Dataset::open(&generation_uri).await.unwrap());
    assert!(direct.manifest().has_managed_blobs());
    assert_eq!(direct.version().version, 1);
    let direct_blobs = direct.take_blobs_by_indices(&[0, 1], "blob").await.unwrap();
    assert_eq!(
        direct_blobs[0]
            .as_ref()
            .unwrap()
            .read()
            .await
            .unwrap()
            .as_ref(),
        vec![7; 1024 * 1024].as_slice()
    );
    assert_eq!(
        direct_blobs[1]
            .as_ref()
            .unwrap()
            .read()
            .await
            .unwrap()
            .as_ref(),
        b"abc"
    );
    let generation = sstable_dataset_builder(&generation_uri, None, None)
        .load()
        .await
        .unwrap();
    assert!(generation.manifest().has_managed_blobs());
    assert_eq!(generation.version().version, 1);
    let blob_children = |schema: &Schema| -> Vec<(String, i32)> {
        schema
            .field("blob")
            .unwrap()
            .children
            .iter()
            .map(|c| (c.name.clone(), c.id))
            .collect()
    };
    assert_eq!(blob_children(generation.schema()), blob_children(&with_ids));
}

/// List generation directory names (`*_gen_*`) present directly under `shard_dir`.
async fn generation_dirs(store: &Storage, shard_dir: &Path) -> Vec<String> {
    let mut dirs: Vec<String> = store
        .list_with_delimiter(Some(shard_dir))
        .await
        .unwrap()
        .common_prefixes
        .into_iter()
        .filter_map(|p| p.filename().map(ToString::to_string))
        .filter(|name| name.contains("_gen_"))
        .collect();
    dirs.sort();
    dirs
}

#[rstest]
#[case::unmaterialized(None, false)]
#[case::data_file_only(Some("_gen_1/_versions/"), false)]
#[case::materialized(Some("_gen_1/bloom_filter.bin"), true)]
#[tokio::test]
async fn test_blob_v2_managed_payloads_survive_per_attempt_flushes_and_replay(
    #[case] fail_under: Option<&str>,
    #[case] has_manifest: bool,
) {
    use crate::dataset::mem_wal::test_util::observable_store_params;
    use futures::TryStreamExt;
    use lance_io::storage::StorageRegistry;

    let (_, _, base_uri, temp_dir) = create_local_store().await;
    let (params, controls) = observable_store_params();
    let (store, base_path) =
        Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), &base_uri, &params)
            .await
            .unwrap();
    let external_dir = tempfile::tempdir().unwrap();
    let external_path = external_dir.path().join("external.bin");
    std::fs::write(&external_path, b"external").unwrap();
    let external_uri = format!("file://{}", external_path.display());
    let shard_id = Uuid::new_v4();
    let first = create_blob_v2_batch(
        0,
        &[
            BlobTestValue::Bytes(b"abc".to_vec()),
            BlobTestValue::Bytes(b"de".to_vec()),
            BlobTestValue::Bytes(b"12345".to_vec()),
            BlobTestValue::Bytes(b"123456".to_vec()),
            BlobTestValue::Bytes(vec![7; 1024 * 1024]),
            BlobTestValue::Empty,
            BlobTestValue::Null,
            BlobTestValue::Uri(external_uri),
        ],
    );
    let schema = first.schema();
    let second = create_blob_v2_batch(8, &[BlobTestValue::Bytes(b"later".to_vec())]);
    let index_specs = vec![MemIndexSpec::hnsw(
        "vector_idx",
        4,
        "vector",
        lance_linalg::distance::DistanceType::L2,
    )];
    let config = ShardWriterConfig {
        shard_id,
        durable_write: true,
        max_wal_buffer_size: 1,
        max_wal_flush_interval: Some(Duration::from_millis(10)),
        store_params: Some(params),
        ..Default::default()
    };

    let shard_dir = shard_base_path(&base_path, "", &shard_id);
    let blobs_dir = base_path.clone();

    let (payloads_before, orphan_dir) = {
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
        writer.put(vec![first]).await.unwrap();
        writer.put(vec![second]).await.unwrap();

        let row_bytes = match &writer.mode {
            WriterMode::MemTable { state, .. } => {
                state.read().await.memtable.batch_store().row_bytes()
            }
            WriterMode::WalOnly { .. } => unreachable!(),
        };
        assert!(
            row_bytes < 128 * 1024,
            "the 1 MiB payload must not remain resident: {row_bytes} bytes"
        );

        let tailer = WalTailer::new(store.clone(), base_path.clone(), "", config.shard_id);
        for position in [1, 2] {
            let entry = tailer.read_entry(position).await.unwrap().unwrap();
            assert_eq!(entry.generation, Some(1));
            assert_eq!(
                blob_v2_layout(entry.batches[0].schema().field(1)),
                Some(BlobV2Layout::Prepared)
            );
        }

        let first_wal = store
            .stat(&writer.wal_flusher.wal_appender().wal_entry_path(1))
            .await
            .unwrap();
        assert!(first_wal.size < 128 * 1024);

        let scanned = writer.scan().await.unwrap().try_into_batch().await.unwrap();
        let descriptions = scanned
            .column_by_name("blob")
            .unwrap()
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        let kinds = descriptions
            .column_by_name("kind")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt8Array>()
            .unwrap();
        let blob_ids = descriptions
            .column_by_name("blob_id")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        let uris = descriptions
            .column_by_name("blob_uri")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let sizes = descriptions
            .column_by_name("size")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap();
        assert_eq!(kinds.value(0), BlobKind::Inline as u8);
        assert_eq!(sizes.value(0), 3);
        assert_eq!(kinds.value(1), BlobKind::Inline as u8);
        assert_eq!(sizes.value(1), 2);
        assert_eq!(kinds.value(2), BlobKind::ManagedWithBase as u8);
        assert_eq!(kinds.value(3), BlobKind::ManagedWithBase as u8);
        assert_eq!(blob_ids.value(2), MEM_WAL_BLOB_BASE_ID);
        assert_eq!(blob_ids.value(3), MEM_WAL_BLOB_BASE_ID);
        assert_eq!(uris.value(2), uris.value(3));
        assert_eq!(kinds.value(4), BlobKind::ManagedWithBase as u8);
        assert_eq!(blob_ids.value(4), MEM_WAL_BLOB_BASE_ID);
        assert_eq!(kinds.value(5), BlobKind::Inline as u8);
        assert!(descriptions.is_null(6));
        assert_eq!(kinds.value(7), BlobKind::External as u8);
        assert_eq!(kinds.value(8), BlobKind::ManagedWithBase as u8);
        assert_eq!(blob_ids.value(8), MEM_WAL_BLOB_BASE_ID);
        assert_ne!(uris.value(2), uris.value(8));

        let mut point_lookup = writer.scan().await.unwrap();
        point_lookup.filter("id = 0").unwrap();
        let point_lookup = point_lookup.try_into_batch().await.unwrap();
        assert_eq!(point_lookup.num_rows(), 1);
        assert_eq!(
            blob_v2_layout(point_lookup.schema().field(1)),
            Some(BlobV2Layout::Descriptor)
        );

        let payloads = blob_sidecars(store.as_ref(), &blobs_dir).await;
        assert_eq!(payloads.len(), 3, "two packed puts plus one dedicated blob");
        assert!(
            generation_dirs(store.as_ref(), &shard_dir).await.is_empty(),
            "puts must not create generation directories before flush"
        );

        let orphan = if let Some(fail_under) = fail_under {
            controls.fail_writes_under(fail_under);
            assert!(writer.close().await.is_err());
            controls.clear_write_failures();
            let dirs = generation_dirs(store.as_ref(), &shard_dir).await;
            assert_eq!(dirs.len(), 1);
            let orphan_dir = dirs[0].clone();
            assert!(
                blob_sidecars(store.as_ref(), &shard_dir.clone().join(orphan_dir.as_str()))
                    .await
                    .is_empty(),
                "no blob files live inside a generation directory"
            );
            let orphan_uri = format!("{base_uri}/_mem_wal/{shard_id}/{orphan_dir}");
            let opened = sstable_dataset_builder(&orphan_uri, None, None)
                .load()
                .await;
            if has_manifest {
                assert_eq!(opened.unwrap().count_rows(None).await.unwrap(), 9);
            } else {
                assert!(matches!(opened, Err(Error::DatasetNotFound { .. })));
            }
            Some(orphan_dir)
        } else {
            None
        };
        (payloads, orphan)
    };

    // Reopen replays generation 1 and can append directly into it without
    // colliding with the predecessor's orphaned generation directory or payloads.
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
    assert_eq!(writer.memtable_stats().await.unwrap().row_count, 9);
    let manifest = writer.manifest().await.unwrap().unwrap();
    assert!(manifest.sstables.is_empty());

    writer
        .put(vec![create_blob_v2_batch(
            9,
            &[BlobTestValue::Bytes(b"successor".to_vec())],
        )])
        .await
        .unwrap();
    let payloads_after = blob_sidecars(store.as_ref(), &blobs_dir).await;
    assert_eq!(payloads_after.len(), 4);
    for path in &payloads_before {
        assert!(payloads_after.contains(path));
    }

    writer.close().await.unwrap();
    let manifest = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 10)
        .latest()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.sstables.len(), 1);
    let published = &manifest.sstables[0];
    assert_eq!(published.generation, 1);
    assert!(
        published.in_memory_bytes.unwrap_or(0) >= 1024 * 1024,
        "in_memory_bytes must include managed payload bytes: {:?}",
        published.in_memory_bytes
    );

    // If the predecessor left an orphan generation directory, the successor must
    // have flushed to a distinct directory, and deleting the orphan must leave
    // the published SSTable and shared payloads intact.
    if let Some(orphan_dir) = orphan_dir {
        assert_ne!(published.path, orphan_dir);
        std::fs::remove_dir_all(
            temp_dir
                .path()
                .join("_mem_wal")
                .join(shard_id.to_string())
                .join(&orphan_dir),
        )
        .unwrap();
    }

    let generation_uri = format!(
        "{}/_mem_wal/{}/{}",
        base_uri.trim_end_matches('/'),
        shard_id,
        published.path
    );
    let dataset = sstable_dataset_builder(&generation_uri, None, None)
        .with_allow_external_blob_outside_bases(true)
        .load()
        .await
        .unwrap();
    assert!(dataset.manifest().has_managed_blobs());
    assert_eq!(dataset.version().version, 1);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 10);

    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap();
    let rows = scan.try_into_batch().await.unwrap();
    let ids = rows
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int32Array>()
        .unwrap();
    assert_eq!(ids.values().as_ref(), &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let dataset = Arc::new(dataset);
    let stored_blobs = dataset
        .take_blobs_by_indices(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "blob")
        .await
        .unwrap();
    let dedicated = vec![7; 1024 * 1024];
    let expected_blobs: [Option<&[u8]>; 10] = [
        Some(b"abc"),
        Some(b"de"),
        Some(b"12345"),
        Some(b"123456"),
        Some(&dedicated),
        Some(b""),
        None,
        Some(b"external"),
        Some(b"later"),
        Some(b"successor"),
    ];
    assert_eq!(stored_blobs.len(), expected_blobs.len());
    for (stored, expected) in stored_blobs.into_iter().zip(expected_blobs) {
        let actual = match stored {
            Some(blob) => Some(blob.read().await.unwrap()),
            None => None,
        };
        assert_eq!(actual.as_deref(), expected);
    }

    // Compaction-style logical read rewritten into a non-managed base table must
    // not leak FLAG_MANAGED_BLOBS onto the base table.
    let logical_batches: Vec<RecordBatch> = dataset
        .scan_blobs_as_logical()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let plain_schema = Arc::new(ArrowSchema::new_with_metadata(
        logical_batches[0].schema().fields().clone(),
        std::collections::HashMap::from([(
            lance_table::feature_flags::MANAGED_BLOBS_META_KEY.to_string(),
            "false".to_string(),
        )]),
    ));
    let plain_batches: Vec<RecordBatch> = logical_batches
        .into_iter()
        .map(|b| RecordBatch::try_new(plain_schema.clone(), b.columns().to_vec()).unwrap())
        .collect();
    let base_target_dir = tempfile::tempdir().unwrap();
    let base_target_uri = format!("file://{}", base_target_dir.path().display());
    let compacted = Dataset::write(
        arrow_array::RecordBatchIterator::new(plain_batches.into_iter().map(Ok), plain_schema),
        &base_target_uri,
        Some(crate::dataset::WriteParams {
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            allow_external_blob_outside_bases: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(!compacted.manifest().has_managed_blobs());
    assert_eq!(compacted.count_rows(None).await.unwrap(), 10);

    let reopened = ShardWriter::open(store, base_path, base_uri, config, schema, index_specs)
        .await
        .unwrap();
    assert_eq!(reopened.memtable_stats().await.unwrap().row_count, 0);
    reopened.close().await.unwrap();
}

#[rstest]
#[case::same_index(Some("id_idx"))]
#[case::successor_removes_index(None)]
#[tokio::test]
async fn test_concurrent_blob_generation_takeover_writes_independent_dirs(
    #[case] successor_index: Option<&str>,
) {
    use crate::dataset::mem_wal::scanner::exec::compute_pk_hash_from_scalars;
    use crate::dataset::mem_wal::scanner::{
        LsmDataSourceCollector, LsmPointLookupPlanner, LsmScanner, ShardSnapshot,
    };
    use crate::dataset::mem_wal::test_util::observable_store_params;
    use crate::index::DatasetIndexExt;
    use crate::session::Session;
    use arrow_array::RecordBatchIterator;
    use datafusion::common::ScalarValue;
    use lance_core::utils::bloomfilter::sbbf::Sbbf;
    use lance_io::storage::StorageRegistry;

    let (_, _, uri, temp) = create_local_store().await;
    let (first_params, first_controls) = observable_store_params();
    let (next_params, _) = observable_store_params();
    let (first_store, base) =
        Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), &uri, &first_params)
            .await
            .unwrap();
    let (next_store, _) =
        Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), &uri, &next_params)
            .await
            .unwrap();
    let shard_id = Uuid::new_v4();
    let original = create_blob_v2_batch(
        0,
        &[
            BlobTestValue::Bytes(b"old packed".to_vec()),
            BlobTestValue::Bytes(b"dedicated data".to_vec()),
        ],
    );
    let updated = create_blob_v2_batch(0, &[BlobTestValue::Bytes(b"latest".to_vec())]);
    let schema = original.schema();
    let base_row = create_blob_v2_batch(90, &[BlobTestValue::Bytes(b"base".to_vec())]);
    Dataset::write(
        RecordBatchIterator::new([Ok(base_row)].into_iter(), schema.clone()),
        &uri,
        None,
    )
    .await
    .unwrap();
    let shared_session = Arc::new(Session::default());
    let config = ShardWriterConfig {
        shard_id,
        durable_write: true,
        max_wal_buffer_size: 1,
        max_wal_flush_interval: Some(Duration::from_millis(10)),
        store_params: Some(first_params),
        session: Some(shared_session.clone()),
        ..Default::default()
    };
    let first = ShardWriter::open(
        first_store.clone(),
        base.clone(),
        uri.clone(),
        config.clone(),
        schema.clone(),
        vec![MemIndexSpec::btree("id_idx", 0, "id")],
    )
    .await
    .unwrap();
    first.put(vec![original]).await.unwrap();
    first.put(vec![updated]).await.unwrap();

    // Hold the predecessor mid-flush while the successor claims the shard and
    // flushes generation 1 to its own independent directory.
    first_controls.hold_sstable_puts();
    let first_fence = first.force_freeze_active().await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while first_controls.sstable_attempts() == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();

    let next_indices = successor_index
        .map(|name| MemIndexSpec::btree(name, 0, "id"))
        .into_iter()
        .collect();
    let successor = ShardWriter::open(
        next_store.clone(),
        base.clone(),
        uri.clone(),
        ShardWriterConfig {
            store_params: Some(next_params.clone()),
            ..config
        },
        schema.clone(),
        next_indices,
    )
    .await
    .unwrap();
    let successor_fence = successor.force_freeze_active().await.unwrap();
    successor_fence.wait().await.unwrap();

    // Release the fenced predecessor: its flush finishes into its own orphan
    // directory and is fenced at shard manifest commit.
    first_controls.release_sstable_puts();
    assert!(first_fence.wait().await.is_err());
    assert!(first.close().await.is_err());
    successor.close().await.unwrap();

    let manifest = ShardManifestStore::new(next_store.clone(), &base, "", shard_id, 1)
        .refresh_latest()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.current_generation, 2);
    assert_eq!(manifest.replay_after_wal_entry_position, 3);
    assert_eq!(manifest.sstables.len(), 1);
    let published_dir = manifest.sstables[0].path.clone();

    let shard_dir = shard_base_path(&base, "", &shard_id);
    let all_dirs = generation_dirs(next_store.as_ref(), &shard_dir).await;
    assert_eq!(
        all_dirs.len(),
        2,
        "predecessor and successor must write separate generation dirs: {all_dirs:?}"
    );
    for dir in &all_dirs {
        if dir != &published_dir {
            std::fs::remove_dir_all(
                temp.path()
                    .join("_mem_wal")
                    .join(shard_id.to_string())
                    .join(dir),
            )
            .unwrap();
        }
    }

    let generation_uri = format!("{uri}/_mem_wal/{shard_id}/{published_dir}");
    let dataset = Arc::new(
        sstable_dataset_builder(&generation_uri, Some(shared_session), Some(next_params))
            .load()
            .await
            .unwrap(),
    );
    assert_eq!(dataset.version().version, 1);
    assert!(dataset.manifest().has_managed_blobs());
    let indices = dataset.load_indices().await.unwrap();
    let names = indices
        .iter()
        .map(|index| index.name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(names, successor_index.into_iter().collect::<Vec<_>>());
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);

    let bloom = next_store
        .read_one_all(
            &shard_dir
                .join(published_dir.as_str())
                .join("bloom_filter.bin"),
        )
        .await
        .unwrap();
    let bloom = Sbbf::new(&bloom).unwrap();
    for id in [0, 1] {
        assert!(
            bloom.check_hash(compute_pk_hash_from_scalars(&[ScalarValue::Int32(Some(
                id
            ))]))
        );
    }

    let snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(2)
        .with_sstable(1, published_dir);
    let cache: Arc<dyn crate::dataset::mem_wal::scanner::DatasetCache> =
        Arc::new(SsTableCache::new(8));
    let base_ds = Arc::new(Dataset::open(&uri).await.unwrap());
    let lsm_batch = LsmScanner::new(base_ds.clone(), vec![snapshot.clone()], vec!["id".into()])
        .with_sstable_cache(cache.clone())
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(lsm_batch.num_rows(), 3);

    let collector = LsmDataSourceCollector::new(base_ds, vec![snapshot]);
    let planner = LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema)
        .unwrap()
        .with_sstable_cache(cache)
        .with_bloom_filter(1, Arc::new(bloom));
    assert!(
        planner
            .lookup(&[ScalarValue::Int32(Some(0))], Some(&["id".into()]))
            .await
            .unwrap()
            .is_some()
    );

    let blobs = dataset
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"dedicated data"
    );
    assert_eq!(
        blobs[1].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"latest"
    );
}

#[derive(Clone, Copy)]
enum BlobSchemaEvolution {
    Rename,
    Drop,
    Add,
}

// rstest cases do not inherit a test's lint attributes.
#[allow(deprecated)] // Exercises the full-config API during migration.
async fn open_dataset_writer(dataset: &Dataset, config: ShardWriterConfig) -> ShardWriter {
    use crate::dataset::mem_wal::DatasetMemWalExt;
    dataset
        .mem_wal_writer(config.shard_id, config)
        .await
        .unwrap()
}

#[rstest]
#[case::rename(BlobSchemaEvolution::Rename)]
#[case::drop(BlobSchemaEvolution::Drop)]
#[case::add(BlobSchemaEvolution::Add)]
#[tokio::test]
async fn test_blob_v2_takeover_after_schema_evolution_flushes_fresh_generation(
    #[case] evolution: BlobSchemaEvolution,
) {
    use crate::dataset::mem_wal::DatasetMemWalExt;
    use crate::dataset::mem_wal::scanner::{LsmScanner, ShardSnapshot};
    use crate::dataset::mem_wal::test_util::observable_store_params;
    use crate::dataset::{ColumnAlteration, NewColumnTransform, WriteParams};
    use arrow_array::{Int32Array, RecordBatchIterator};
    use arrow_schema::Field;
    use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY;

    let tmp = tempfile::tempdir().unwrap();
    let uri = format!("file://{}/base", tmp.path().display());
    let (params, controls) = observable_store_params();

    let make_batch = |ids: &[i32], labels: &[&str], payloads: &[&[u8]]| {
        let mut blobs = crate::blob::BlobArrayBuilder::new(payloads.len());
        for p in payloads {
            blobs.push_bytes(*p).unwrap();
        }
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(
                [(LANCE_UNENFORCED_PRIMARY_KEY.to_string(), "true".to_string())].into(),
            ),
            Field::new("label", DataType::Utf8, true),
            crate::blob::blob_field_with_options(
                "blob",
                true,
                crate::blob::BlobFieldOptions {
                    inline_size_threshold: Some(4),
                    dedicated_size_threshold: std::num::NonZeroUsize::new(16),
                },
            ),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(ids.to_vec())),
                Arc::new(StringArray::from(labels.to_vec())),
                blobs.finish().unwrap(),
            ],
        )
        .unwrap()
    };

    let seed = make_batch(&[1], &["base"], &[b"base-payload"]);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(seed.clone())], seed.schema()),
        &uri,
        Some(WriteParams {
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            store_params: Some(params.clone()),
            ..Default::default()
        }),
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
    let config = ShardWriterConfig {
        shard_id,
        durable_write: true,
        max_wal_buffer_size: 1,
        max_wal_flush_interval: Some(Duration::from_millis(10)),
        ..Default::default()
    };
    let writer = open_dataset_writer(&dataset, config.clone()).await;
    let dir_id = writer.config().dir_id.clone();
    let manifest_store = writer.manifest_store();
    writer
        .put(vec![make_batch(
            &[2, 3],
            &["packed-label", "dedicated-label"],
            &[b"packed!", b"dedicated blob payload bytes"],
        )])
        .await
        .unwrap();

    // Crash after writing the data file so an orphan generation dir exists on disk.
    controls.fail_writes_under("_gen_1/bloom_filter.bin");
    assert!(writer.close().await.is_err());
    controls.clear_write_failures();
    assert!(
        manifest_store
            .refresh_latest()
            .await
            .unwrap()
            .unwrap()
            .sstables
            .is_empty()
    );

    // Evolve the base table's schema before the successor takes over.
    match evolution {
        BlobSchemaEvolution::Rename => {
            dataset
                .alter_columns(&[ColumnAlteration::new("label".into()).rename("title".into())])
                .await
                .unwrap();
        }
        BlobSchemaEvolution::Drop => {
            dataset.drop_columns(&["label"]).await.unwrap();
        }
        BlobSchemaEvolution::Add => {
            dataset
                .add_columns(
                    NewColumnTransform::SqlExpressions(vec![(
                        "extra".to_string(),
                        "CAST(NULL AS INT)".to_string(),
                    )]),
                    None,
                    None,
                )
                .await
                .unwrap();
        }
    }

    let successor = open_dataset_writer(&dataset, config).await;
    successor.close().await.unwrap();

    let published = manifest_store.refresh_latest().await.unwrap().unwrap();
    assert_eq!(published.sstables.len(), 1);
    let sstable = &published.sstables[0];
    let gen_uri =
        crate::dataset::mem_wal::util::sstable_uri(&uri, &dir_id, &shard_id, &sstable.path);
    let generation = Arc::new(
        sstable_dataset_builder(&gen_uri, Some(dataset.session()), Some(params))
            .load()
            .await
            .unwrap(),
    );
    assert_eq!(generation.version().version, 1);
    assert!(generation.manifest().has_managed_blobs());
    let blobs = generation
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"packed!"
    );
    assert_eq!(
        blobs[1].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"dedicated blob payload bytes"
    );

    let snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(published.current_generation)
        .with_sstable(sstable.generation, sstable.path.clone());
    let lsm = LsmScanner::new(
        Arc::new(dataset.clone()),
        vec![snapshot],
        vec!["id".to_string()],
    )
    .with_mem_wal_dir_id(&dir_id);
    let expected_col = match evolution {
        BlobSchemaEvolution::Rename => "title",
        BlobSchemaEvolution::Drop => "id",
        BlobSchemaEvolution::Add => "extra",
    };
    let scanned = lsm
        .project(&["id", expected_col])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(scanned.num_rows(), 3);
    if matches!(evolution, BlobSchemaEvolution::Rename) {
        let mut titles: Vec<&str> = (0..scanned.num_rows())
            .map(|r| {
                scanned["title"]
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap()
                    .value(r)
            })
            .collect();
        titles.sort();
        assert_eq!(titles, vec!["base", "dedicated-label", "packed-label"]);
    }
}

#[tokio::test]
#[allow(deprecated)] // Exercises the full-config API during migration.
async fn test_blob_v2_nested_btree_uses_v1_index_with_sstable_cache() {
    use crate::dataset::WriteParams;
    use crate::dataset::mem_wal::DatasetMemWalExt;
    use crate::dataset::mem_wal::scanner::{LsmScanner, ShardSnapshot};
    use crate::index::CreateIndexBuilder;
    use arrow_array::{Int32Array, RecordBatchIterator};
    use arrow_schema::{Field, Fields};
    use datafusion::physical_plan::displayable;
    use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY;
    use lance_index::IndexType;
    use lance_index::scalar::ScalarIndexParams;

    let tmp = tempfile::tempdir().unwrap();
    let uri = format!("file://{}/base", tmp.path().display());
    let attrs_fields = Fields::from(vec![Field::new("code", DataType::Int32, true)]);
    let make_batch = |rows: &[(i32, Option<i32>, &[u8])]| {
        let mut blobs = crate::blob::BlobArrayBuilder::new(rows.len());
        for (_, _, p) in rows {
            blobs.push_bytes(*p).unwrap();
        }
        let ids: Vec<i32> = rows.iter().map(|(id, _, _)| *id).collect();
        let codes: Vec<Option<i32>> = rows.iter().map(|(_, c, _)| *c).collect();
        let attrs = StructArray::new(
            attrs_fields.clone(),
            vec![Arc::new(Int32Array::from(codes)) as ArrayRef],
            None,
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(
                [(LANCE_UNENFORCED_PRIMARY_KEY.to_string(), "true".to_string())].into(),
            ),
            Field::new("attrs", DataType::Struct(attrs_fields.clone()), true),
            crate::blob::blob_field_with_options(
                "blob",
                true,
                crate::blob::BlobFieldOptions {
                    inline_size_threshold: Some(4),
                    dedicated_size_threshold: std::num::NonZeroUsize::new(16),
                },
            ),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(attrs),
                blobs.finish().unwrap(),
            ],
        )
        .unwrap()
    };

    let seed = make_batch(&[(1, Some(10), b"seed-blob-data")]);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(seed.clone())], seed.schema()),
        &uri,
        Some(WriteParams {
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    CreateIndexBuilder::new(
        &mut dataset,
        &["attrs.code"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .name("nested_code_idx".to_string())
    .await
    .unwrap();
    dataset
        .initialize_mem_wal()
        .unsharded()
        .maintained_indexes(Vec::<String>::new())
        .execute()
        .await
        .unwrap();
    dataset
        .update_mem_wal_maintained_indexes(Some(vec!["nested_code_idx".into()]))
        .await
        .unwrap();

    let shard_id = Uuid::new_v4();
    let writer = dataset
        .mem_wal_writer(shard_id, ShardWriterConfig::new(shard_id))
        .await
        .unwrap();
    let dir_id = writer.config().dir_id.clone();
    let manifest_store = writer.manifest_store();
    writer
        .put(vec![make_batch(&[
            (2, Some(7), b"packed-seven"),
            (3, Some(8), b"dedicated-eight-payload"),
            (4, None, b"packed-null"),
        ])])
        .await
        .unwrap();
    writer.close().await.unwrap();

    let published = manifest_store.refresh_latest().await.unwrap().unwrap();
    assert_eq!(published.sstables.len(), 1);
    let sstable = &published.sstables[0];
    let snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(published.current_generation)
        .with_sstable(sstable.generation, sstable.path.clone());
    let cache: Arc<dyn crate::dataset::mem_wal::scanner::DatasetCache> =
        Arc::new(SsTableCache::new(8));
    let scanner = LsmScanner::new(
        Arc::new(dataset.clone()),
        vec![snapshot],
        vec!["id".to_string()],
    )
    .with_mem_wal_dir_id(&dir_id)
    .with_sstable_cache(cache)
    .project(&["id"])
    .unwrap()
    .filter("attrs.code = 7")
    .unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let explain = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        explain.contains("ScalarIndexQuery"),
        "expected v1 nested BTree index selection even with SsTableCache:\n{explain}"
    );
    let result = scanner.try_into_batch().await.unwrap();
    assert_eq!(result.num_rows(), 1);
    assert_eq!(
        result["id"]
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .value(0),
        2
    );
}

#[tokio::test]
async fn test_mem_wal_keeps_small_blobs_inline_without_sidecars() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let shard_id = Uuid::new_v4();
    let first = create_blob_v2_batch(0, &[BlobTestValue::Bytes(vec![1])]);
    let schema = first.schema();
    let second = create_blob_v2_batch(1, &[BlobTestValue::Bytes(vec![2])]);
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        ShardWriterConfig {
            shard_id,
            durable_write: false,
            ..Default::default()
        },
        schema,
        vec![],
    )
    .await
    .unwrap();
    writer.put(vec![first]).await.unwrap();
    writer.put(vec![second]).await.unwrap();

    assert!(blob_sidecars(store.as_ref(), &base_path).await.is_empty());

    let scanned = writer.scan().await.unwrap().try_into_batch().await.unwrap();
    let descriptions = scanned["blob"]
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    let kinds = descriptions
        .column_by_name("kind")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt8Array>()
        .unwrap();
    let sizes = descriptions
        .column_by_name("size")
        .unwrap()
        .as_any()
        .downcast_ref::<arrow_array::UInt64Array>()
        .unwrap();
    assert_eq!(kinds.value(0), BlobKind::Inline as u8);
    assert_eq!(kinds.value(1), BlobKind::Inline as u8);
    assert_eq!(sizes.value(0), 1);
    assert_eq!(sizes.value(1), 1);
    writer.close().await.unwrap();

    // Flushing and opening an all-inline Blob v2 generation succeeds even
    // though `blobs_1/` was never created on storage.
    let manifest = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 2)
        .latest()
        .await
        .unwrap()
        .unwrap();
    let gen_uri = format!(
        "{base_uri}/_mem_wal/{shard_id}/{}",
        manifest.sstables[0].path
    );
    let dataset = Arc::new(
        sstable_dataset_builder(&gen_uri, None, None)
            .load()
            .await
            .unwrap(),
    );
    let blobs = dataset
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        &[1]
    );
    assert_eq!(
        blobs[1].as_ref().unwrap().read().await.unwrap().as_ref(),
        &[2]
    );
}

#[tokio::test]
async fn test_rejected_blob_put_does_not_leave_sidecars() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let shard_id = Uuid::new_v4();
    let rejected = create_blob_v2_batch(
        0,
        &[
            BlobTestValue::Bytes(vec![7; 9]),
            BlobTestValue::Uri("relative-uri".to_string()),
        ],
    );
    let schema = rejected.schema();
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        ShardWriterConfig {
            shard_id,
            durable_write: false,
            max_memtable_rows: 2,
            ..Default::default()
        },
        schema,
        vec![],
    )
    .await
    .unwrap();
    assert!(writer.put(vec![rejected.clone()]).await.is_err());

    assert!(blob_sidecars(store.as_ref(), &base_path).await.is_empty());

    writer
        .put(vec![create_blob_v2_batch(
            2,
            &[BlobTestValue::Bytes(vec![8])],
        )])
        .await
        .unwrap();
    // With one pending row, the same invalid URI must fail before rotation.
    let before = writer.memtable_stats().await.unwrap();
    let error = writer.put(vec![rejected]).await.unwrap_err();
    assert!(error.to_string().contains("not a valid absolute URI"));
    let after = writer.memtable_stats().await.unwrap();
    assert_eq!(after.generation, before.generation);
    assert_eq!(after.row_count, 1);
    writer
        .put(vec![create_blob_v2_batch(
            3,
            &[
                BlobTestValue::Uri("s3://bucket/key".to_string()),
                BlobTestValue::Null,
            ],
        )])
        .await
        .unwrap();
    writer.close().await.unwrap();
    assert!(blob_sidecars(store.as_ref(), &base_path).await.is_empty());
}

#[tokio::test]
async fn test_blob_descriptor_filter_on_fresh_vector_scan() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let batch = create_blob_v2_batch(0, &[BlobTestValue::Bytes(vec![7; 9]), BlobTestValue::Empty]);
    let writer = ShardWriter::open(
        store,
        base_path,
        base_uri,
        ShardWriterConfig {
            durable_write: false,
            ..Default::default()
        },
        batch.schema(),
        vec![],
    )
    .await
    .unwrap();
    writer.put(vec![batch]).await.unwrap();

    let mut full = writer.scan().await.unwrap();
    full.filter("blob.size > 0").unwrap();
    assert_eq!(full.try_into_batch().await.unwrap().num_rows(), 1);

    let mut vector = writer.scan().await.unwrap();
    vector.filter("blob.size > 0").unwrap();
    vector
        .nearest("vector", &Float32Array::from(vec![0.0, 1.0]), 1)
        .unwrap();
    assert_eq!(vector.try_into_batch().await.unwrap().num_rows(), 1);
    writer.close().await.unwrap();
}

/// Round-trip `batch` through Arrow IPC, the way a writer service receives it:
/// the decoded columns all share the one allocation holding the message body.
fn ipc_round_trip(batch: &RecordBatch) -> RecordBatch {
    let mut bytes = Vec::new();
    {
        let mut writer =
            arrow_ipc::writer::StreamWriter::try_new(&mut bytes, &batch.schema()).unwrap();
        writer.write(batch).unwrap();
        writer.finish().unwrap();
    }
    let mut reader =
        arrow_ipc::reader::StreamReader::try_new(std::io::Cursor::new(bytes), None).unwrap();
    reader.next().unwrap().unwrap()
}

/// Blob layouts the writer prepares differently: dedicated objects, a shared
/// pack, inline bytes, a mix of nulls, empties and external URIs, and a blob
/// nested in a struct next to an ordinary field.
#[derive(Clone, Copy, Debug)]
enum Layout {
    Dedicated,
    Packed,
    Inline,
    Mixed,
    Nested,
}

const LAYOUT_ROWS: usize = 64;
const LAYOUT_PAYLOAD: usize = 64 * 1024;

/// A LAION-like batch (key, view-type caption, blob, vector) for `layout`.
fn layout_batch(layout: Layout, external_uri: &str) -> RecordBatch {
    use arrow_array::StringViewArray;
    let (inline, dedicated) = match layout {
        Layout::Dedicated => (4, 8),
        Layout::Inline => (2 * LAYOUT_PAYLOAD, 4 * LAYOUT_PAYLOAD),
        _ => (1024, 4 * LAYOUT_PAYLOAD),
    };
    let image = crate::blob::blob_field_with_options(
        "image",
        true,
        crate::blob::BlobFieldOptions {
            inline_size_threshold: Some(inline),
            dedicated_size_threshold: std::num::NonZeroUsize::new(dedicated),
        },
    );
    let mut blobs = crate::blob::BlobArrayBuilder::new(LAYOUT_ROWS);
    for i in 0..LAYOUT_ROWS {
        match (layout, i % 4) {
            (Layout::Mixed, 1) => blobs.push_null().unwrap(),
            (Layout::Mixed, 2) => blobs.push_empty().unwrap(),
            (Layout::Mixed, 3) => blobs.push_uri(external_uri.to_string()).unwrap(),
            _ => blobs.push_bytes(vec![i as u8; LAYOUT_PAYLOAD]).unwrap(),
        }
    }
    let blobs = blobs.finish().unwrap();
    let (image_field, image_column) = if matches!(layout, Layout::Nested) {
        let note = Arc::new(arrow_schema::Field::new("note", DataType::Utf8, false));
        let notes = Arc::new(arrow_array::StringArray::from_iter_values(
            (0..LAYOUT_ROWS).map(|i| format!("note {i}")),
        )) as ArrayRef;
        let image = Arc::new(image);
        let meta = StructArray::from(vec![(note.clone(), notes), (image.clone(), blobs)]);
        (
            arrow_schema::Field::new("meta", meta.data_type().clone(), false),
            Arc::new(meta) as ArrayRef,
        )
    } else {
        (image, blobs)
    };
    let id = arrow_schema::Field::new("id", DataType::Int32, false).with_metadata(
        std::collections::HashMap::from([(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        )]),
    );
    let caption = arrow_schema::Field::new("caption", DataType::Utf8View, false);
    let vector = arrow_schema::Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
            2,
        ),
        false,
    );
    RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![id, caption, image_field, vector])),
        vec![
            Arc::new(arrow_array::Int32Array::from_iter_values(
                0..LAYOUT_ROWS as i32,
            )),
            Arc::new(StringViewArray::from_iter_values(
                (0..LAYOUT_ROWS).map(|i| format!("a caption long enough to leave the view {i}")),
            )),
            image_column,
            Arc::new(
                arrow_array::FixedSizeListArray::try_new_from_values(
                    Float32Array::from_iter_values((0..LAYOUT_ROWS * 2).map(|v| v as f32)),
                    2,
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap()
}

#[rstest]
#[tokio::test]
async fn test_prepared_batches_do_not_retain_dropped_payloads(
    #[values(
        Layout::Dedicated,
        Layout::Packed,
        Layout::Inline,
        Layout::Mixed,
        Layout::Nested
    )]
    layout: Layout,
    #[values(false, true)] durable_write: bool,
) {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let external_dir = tempfile::tempdir().unwrap();
    let external_path = external_dir.path().join("external.bin");
    std::fs::write(&external_path, b"external").unwrap();
    let batch = ipc_round_trip(&layout_batch(
        layout,
        &format!("file://{}", external_path.display()),
    ));
    let writer = ShardWriter::open(
        store,
        base_path,
        base_uri,
        ShardWriterConfig {
            shard_id: Uuid::new_v4(),
            durable_write,
            ..Default::default()
        },
        batch.schema(),
        vec![],
    )
    .await
    .unwrap();
    writer.put(vec![batch.clone()]).await.unwrap();

    // Inline payloads stay in the MemTable by design; every other layout
    // drops its payloads and keeps a few KiB of keys, captions and pointers.
    let payloads = LAYOUT_ROWS * LAYOUT_PAYLOAD;
    let retained = writer.memory().retained_bytes();
    let bound = if matches!(layout, Layout::Inline) {
        2 * payloads
    } else {
        payloads / 16
    };
    assert!(retained < bound, "{layout:?}: retained {retained} bytes");

    let scanned = writer.scan().await.unwrap().try_into_batch().await.unwrap();
    for name in ["id", "caption", "vector"] {
        assert_eq!(
            scanned[name].as_ref(),
            batch[name].as_ref(),
            "{layout:?}: {name}"
        );
    }
    if matches!(layout, Layout::Nested) {
        let note = |b: &RecordBatch| {
            b["meta"]
                .as_any()
                .downcast_ref::<StructArray>()
                .unwrap()
                .column(0)
                .clone()
        };
        assert_eq!(note(&scanned).as_ref(), note(&batch).as_ref());
    }
    writer.close().await.unwrap();
}

/// A caller that slices one large batch into several puts: each put must copy
/// only its own rows, not the whole parent.
#[tokio::test]
async fn test_sliced_puts_copy_only_their_rows() {
    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let batch = ipc_round_trip(&layout_batch(Layout::Packed, "unused"));
    let writer = ShardWriter::open(
        store,
        base_path,
        base_uri,
        ShardWriterConfig {
            shard_id: Uuid::new_v4(),
            durable_write: true,
            ..Default::default()
        },
        batch.schema(),
        vec![],
    )
    .await
    .unwrap();
    let quarter = LAYOUT_ROWS / 4;
    for i in 0..4 {
        writer
            .put(vec![batch.slice(i * quarter, quarter)])
            .await
            .unwrap();
    }
    let retained = writer.memory().retained_bytes();
    assert!(
        retained < LAYOUT_ROWS * LAYOUT_PAYLOAD / 16,
        "retained {retained} bytes"
    );
    let scanned = writer.scan().await.unwrap().try_into_batch().await.unwrap();
    assert_eq!(scanned["id"].as_ref(), batch["id"].as_ref());
    writer.close().await.unwrap();
}

#[test]
fn test_batches_without_replaced_columns_are_not_copied() {
    let batch = ipc_round_trip(&create_blob_v2_batch(0, &[BlobTestValue::Null]));
    let prepared = own_prepared_columns(&batch, batch.clone()).unwrap();
    for (before, after) in batch.columns().iter().zip(prepared.columns()) {
        assert!(Arc::ptr_eq(before, after));
    }
}

/// Largest allocation any buffer reachable from `data` keeps alive.
fn largest_allocation(data: &arrow::array::ArrayData) -> usize {
    let own = data
        .buffers()
        .iter()
        .chain(data.nulls().map(|nulls| nulls.buffer()))
        .map(|buffer| buffer.capacity().max(buffer.len()))
        .max()
        .unwrap_or(0);
    data.child_data()
        .iter()
        .map(largest_allocation)
        .fold(own, usize::max)
}

/// Columns that preparation passes through, view-type columns (also nested), and the
/// non-blob children of a struct it rebuilds must all stop pointing into the
/// input allocation once any column is replaced.
#[test]
fn test_replaced_batches_own_every_column() {
    use arrow_array::{BinaryArray, Int32Array, StringViewArray};
    const ROWS: usize = 16;
    const PAYLOAD: usize = 64 * 1024;
    let payload = BinaryArray::from_iter_values((0..ROWS).map(|i| vec![i as u8; PAYLOAD]));
    let note = StringViewArray::from_iter_values(
        (0..ROWS).map(|i| format!("a note long enough to leave the view {i}")),
    );
    let meta = StructArray::from(vec![
        (
            Arc::new(arrow_schema::Field::new(
                "note",
                arrow_schema::DataType::Utf8View,
                false,
            )),
            Arc::new(note) as ArrayRef,
        ),
        (
            Arc::new(arrow_schema::Field::new(
                "payload",
                arrow_schema::DataType::Binary,
                false,
            )),
            Arc::new(payload.clone()) as ArrayRef,
        ),
    ]);
    let caption = StringViewArray::from_iter_values(
        (0..ROWS).map(|i| format!("a caption long enough to leave the view {i}")),
    );
    let input = ipc_round_trip(
        &RecordBatch::try_from_iter(vec![
            (
                "id",
                Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef,
            ),
            ("caption", Arc::new(caption) as ArrayRef),
            ("meta", Arc::new(meta) as ArrayRef),
            ("payload", Arc::new(payload) as ArrayRef),
        ])
        .unwrap(),
    );
    assert!(largest_allocation(&input["id"].to_data()) >= 2 * ROWS * PAYLOAD);

    // What preparation hands back: payloads replaced, the struct rebuilt
    // around its original `note` child, everything else passed through.
    let small =
        |len| Arc::new(BinaryArray::from_iter_values((0..len).map(|_| [0u8; 4]))) as ArrayRef;
    let input_meta = input["meta"]
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    let rebuilt_meta = StructArray::new(
        input_meta.fields().clone(),
        vec![input_meta.column(0).clone(), small(ROWS)],
        None,
    );
    let prepared = RecordBatch::try_new(
        input.schema(),
        vec![
            input["id"].clone(),
            input["caption"].clone(),
            Arc::new(rebuilt_meta),
            small(ROWS),
        ],
    )
    .unwrap();

    let owned = own_prepared_columns(&input, prepared.clone()).unwrap();
    for (name, column) in owned.schema().fields().iter().zip(owned.columns()) {
        let largest = largest_allocation(&column.to_data());
        assert!(
            largest < PAYLOAD,
            "column {} still keeps a {largest}-byte allocation alive",
            name.name()
        );
    }
    for (copied, original) in owned.columns().iter().zip(prepared.columns()) {
        assert_eq!(copied.as_ref(), original.as_ref());
    }
}

/// Bytes held by the view data buffers reachable from `array`.
fn view_data_bytes(array: &dyn Array) -> usize {
    fn walk(data: &arrow::array::ArrayData) -> usize {
        let own = match data.data_type() {
            DataType::Utf8View | DataType::BinaryView => {
                data.buffers().iter().skip(1).map(|b| b.len()).sum()
            }
            _ => 0,
        };
        own + data.child_data().iter().map(walk).sum::<usize>()
    }
    walk(&array.to_data())
}

/// Slicing a view column into one-row puts must copy each row's text once,
/// not the parent's whole data buffer per slice, at the top level and nested
/// in a struct or a list.
#[test]
fn test_view_slices_copy_only_their_rows() {
    use arrow_array::{ListArray, StringViewArray};
    use arrow_buffer::OffsetBuffer;
    const ROWS: usize = 64;
    const TEXT: usize = 64 * 1024;
    let text = Arc::new(StringViewArray::from_iter_values(
        (0..ROWS).map(|i| format!("{i:08}").repeat(TEXT / 8)),
    )) as ArrayRef;
    let field = Arc::new(arrow_schema::Field::new("text", DataType::Utf8View, false));
    let nested: [(&str, ArrayRef); 3] = [
        ("top level", text.clone()),
        (
            "struct",
            Arc::new(StructArray::from(vec![(field.clone(), text.clone())])),
        ),
        (
            "list",
            Arc::new(ListArray::new(
                field,
                OffsetBuffer::from_lengths(std::iter::repeat_n(1, ROWS)),
                text,
                None,
            )),
        ),
    ];
    for (name, parent) in nested {
        let copied: usize = (0..ROWS)
            .map(|i| view_data_bytes(own_array(parent.slice(i, 1).as_ref()).as_ref()))
            .sum();
        assert!(copied <= 2 * ROWS * TEXT, "{name}: copied {copied} bytes");
        for i in [0, ROWS - 1] {
            assert_eq!(
                own_array(parent.slice(i, 1).as_ref()).as_ref(),
                parent.slice(i, 1).as_ref()
            );
        }
    }
}

#[tokio::test]
async fn test_mem_wal_put_rejects_unregistered_external_blob_under_deny_policy() {
    use crate::dataset::Session;
    use lance_table_runtime::session::UnregisteredExternalBlobPolicy;

    let (store, base_path, base_uri, _tmp) = create_local_store().await;
    let ext_dir = tempfile::tempdir().unwrap();
    let ext_path = ext_dir.path().join("external.bin");
    std::fs::write(&ext_path, b"external").unwrap();
    let ext_uri = url::Url::from_file_path(&ext_path).unwrap().to_string();

    let batch = create_blob_v2_batch(0, &[BlobTestValue::Uri(ext_uri)]);
    let schema = batch.schema();
    let session = Arc::new(
        Session::default()
            .with_unregistered_external_blob_policy(UnregisteredExternalBlobPolicy::Deny),
    );
    let config = ShardWriterConfig {
        shard_id: Uuid::new_v4(),
        durable_write: true,
        session: Some(session),
        ..Default::default()
    };
    let writer = ShardWriter::open(store, base_path, base_uri, config, schema, vec![])
        .await
        .unwrap();

    let err = writer.put(vec![batch]).await.unwrap_err();
    assert!(
        err.to_string().contains("registered storage bases"),
        "{err}"
    );
    // Subsequent valid put + close remain healthy (writer not poisoned).
    writer
        .put(vec![create_blob_v2_batch(
            1,
            &[BlobTestValue::Bytes(b"ok".to_vec())],
        )])
        .await
        .unwrap();
    writer.close().await.unwrap();
}

/// Replaying an un-drained legacy WAL entry that carries `Packed` or `Dedicated`
/// prepared sidecar descriptors must fail fast rather than emitting descriptors
/// bound to a fresh random data file name whose sidecars do not exist.
#[rstest]
#[case::packed(BlobKind::Packed)]
#[case::dedicated(BlobKind::Dedicated)]
#[tokio::test]
async fn test_replay_rejects_legacy_sidecar_prepared_blobs(#[case] legacy_kind: BlobKind) {
    use crate::blob::{BlobDescriptor, BlobDescriptorArrayBuilder};
    use crate::dataset::mem_wal::wal::WalRetryConfig;
    use crate::dataset::mem_wal::{
        TOMBSTONE, WalAppender, arrow_schema_with_field_ids, relax_non_pk_nullability,
        schema_with_tombstone,
    };
    use arrow_array::{BooleanArray, Int32Array};
    use lance_core::datatypes::Schema as LanceSchema;

    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let logical = create_blob_v2_batch(0, &[BlobTestValue::Bytes(b"seed".to_vec())]);
    let schema = logical.schema();
    let shard_id = Uuid::new_v4();
    let config = ShardWriterConfig {
        shard_id,
        durable_write: true,
        ..Default::default()
    };

    // Initialize shard at epoch 1 and close without writing any rows.
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        config.clone(),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();
    let manifest_store = writer.manifest_store();
    let epoch = writer.epoch();
    writer.abort().await.unwrap();
    drop(writer);

    // Build a prepared batch with a legacy Packed/Dedicated sidecar descriptor.
    let lance_schema = LanceSchema::try_from(schema.as_ref()).unwrap();
    let storage_schema = schema_with_tombstone(&relax_non_pk_nullability(
        &arrow_schema_with_field_ids(&lance_schema),
        &["id".to_string()],
    ));
    let mut blobs = BlobDescriptorArrayBuilder::new("blob")
        .with_field_ids_of(storage_schema.field_with_name("blob").unwrap())
        .unwrap();
    match legacy_kind {
        BlobKind::Packed => blobs
            .push(BlobDescriptor::Packed {
                blob_id: 1,
                offset: 0,
                size: 5,
            })
            .unwrap(),
        BlobKind::Dedicated => blobs
            .push(BlobDescriptor::Dedicated {
                blob_id: 1,
                size: 1024,
            })
            .unwrap(),
        _ => unreachable!(),
    }
    let (blob_field, blob_array) = blobs.finish().unwrap().into_parts();
    let prepared_schema = Arc::new(arrow_schema::Schema::new(vec![
        storage_schema.field_with_name("id").unwrap().clone(),
        blob_field,
        storage_schema.field_with_name(TOMBSTONE).unwrap().clone(),
    ]));
    let legacy_batch = RecordBatch::try_new(
        prepared_schema,
        vec![
            Arc::new(Int32Array::from(vec![1])),
            blob_array,
            Arc::new(BooleanArray::from(vec![false])),
        ],
    )
    .unwrap();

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
    appender
        .append_for_generation(vec![legacy_batch], Some(1), 0)
        .await
        .unwrap();

    let Err(err) = ShardWriter::open(store, base_path, base_uri, config, schema, vec![]).await
    else {
        panic!("expected replay of legacy Packed/Dedicated blobs to fail");
    };
    assert!(
        err.to_string()
            .contains("legacy Packed/Dedicated prepared Blob v2 sidecar descriptors"),
        "unexpected error: {err}"
    );
}

/// If the first replayed WAL entry carries a generation strictly above
/// `manifest.current_generation` while the active memtable is empty, replay
/// must reject the generation gap instead of silently writing its managed
/// blobs under `blobs_{current_generation}`.
#[tokio::test]
async fn test_replay_rejects_generation_gap_on_empty_active() {
    use crate::blob::{BlobDescriptor, BlobDescriptorArrayBuilder};
    use crate::dataset::mem_wal::wal::WalRetryConfig;
    use crate::dataset::mem_wal::{
        TOMBSTONE, WalAppender, arrow_schema_with_field_ids, relax_non_pk_nullability,
        schema_with_tombstone,
    };
    use arrow_array::{BooleanArray, Int32Array};
    use lance_core::datatypes::Schema as LanceSchema;

    let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
    let logical = create_blob_v2_batch(0, &[BlobTestValue::Bytes(b"seed".to_vec())]);
    let schema = logical.schema();
    let shard_id = Uuid::new_v4();
    let config = ShardWriterConfig {
        shard_id,
        durable_write: true,
        ..Default::default()
    };

    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        config.clone(),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();
    let manifest_store = writer.manifest_store();
    let epoch = writer.epoch();
    writer.abort().await.unwrap();
    drop(writer);

    // Plant a managed payload under `{base_path}/_blobs/gen2.blob` while the
    // shard manifest is still at `current_generation = 1`.
    let blobs_2_path = base_path.clone().join("_blobs").join("gen2.blob");
    store.put(&blobs_2_path, b"from-gen-2").await.unwrap();

    let lance_schema = LanceSchema::try_from(schema.as_ref()).unwrap();
    let storage_schema = schema_with_tombstone(&relax_non_pk_nullability(
        &arrow_schema_with_field_ids(&lance_schema),
        &["id".to_string()],
    ));
    let mut blobs = BlobDescriptorArrayBuilder::new("blob")
        .with_field_ids_of(storage_schema.field_with_name("blob").unwrap())
        .unwrap();
    blobs
        .push(BlobDescriptor::Managed {
            base_id: Some(MEM_WAL_BLOB_BASE_ID),
            uri: "_blobs/gen2.blob".to_string(),
            offset: 0,
            size: 10,
        })
        .unwrap();
    let (blob_field, blob_array) = blobs.finish().unwrap().into_parts();
    let prepared_schema = Arc::new(arrow_schema::Schema::new(vec![
        storage_schema.field_with_name("id").unwrap().clone(),
        blob_field,
        storage_schema.field_with_name(TOMBSTONE).unwrap().clone(),
    ]));
    let batch = RecordBatch::try_new(
        prepared_schema,
        vec![
            Arc::new(Int32Array::from(vec![42])),
            blob_array,
            Arc::new(BooleanArray::from(vec![false])),
        ],
    )
    .unwrap();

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
    appender
        .append_for_generation(vec![batch], Some(2), 0)
        .await
        .unwrap();

    let Err(err) = ShardWriter::open(store, base_path, base_uri, config, schema, vec![]).await
    else {
        panic!("expected replay of skipped generation 2 on empty active gen 1 to fail");
    };
    assert!(
        err.to_string()
            .contains("has generation 2 ahead of expected generation 1"),
        "unexpected error: {err}"
    );
}

/// End-to-end lifecycle test:
/// 1. `ShardWriter::put` writes managed Blob v2 payloads directly into
///    `{base}/_blobs/{uuid}.blob`.
/// 2. `cleanup_old_versions` protects active uncompacted MemWAL blobs via the
///    age watermark (even with `delete_unverified = true`) with zero WAL data
///    GETs and zero SSTable GETs, while reclaiming older `_blobs/` orphans.
/// 3. Flushing to an SSTable records `SsTable.blob_bytes` and
///    `SsTable.oldest_write_millis` and registers `BasePath(1, base_uri)`, and
///    `cleanup_old_versions` continues protecting the SSTable's blob across
///    >7-day clock advances.
/// 4. Compacting the SSTable into the base table via `prepare_blob_descriptors_for_target` +
///    `MergeInsertBuilder` adopts the managed blob with zero GET/PUT I/O on `{base}/_blobs/`.
/// 5. Once compaction progress is recorded on `__lance_mem_wal` and the clock
///    clears the watermark margin, unreferenced crashed-put orphans are
///    reclaimed while the compacted live blob stays protected by the base
///    manifest.
/// 6. Deleting all rows from the base table and expiring the old version reclaims the live blob.
#[tokio::test]
#[allow(deprecated)] // Exercises the full-config API during migration.
async fn test_mem_wal_managed_blob_end_to_end_zero_rewrite_compaction_and_gc() {
    use crate::blob::{BlobArrayBuilder, blob_field};
    use crate::dataset::cleanup::{CleanupPolicyBuilder, cleanup_old_versions};
    use crate::dataset::mem_wal::DatasetMemWalExt;
    use crate::dataset::mem_wal::util::{sstable_path, sstable_uri};
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::dataset::write::CommitBuilder;
    use crate::dataset::{MergeInsertBuilder, WhenMatched, WhenNotMatched, WriteParams};
    use crate::utils::temporal::utc_now;
    use arrow_array::{Int32Array, RecordBatchIterator};
    use arrow_schema::{DataType, Field};
    use chrono::TimeDelta;
    use lance_core::datatypes::BlobHandling;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_file::version::LanceFileVersion;
    use lance_index::mem_wal::{CompactedSsTable, ShardStatus};
    use lance_io::storage::StorageParams;
    use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy, TestBackendWrapper};
    use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
    use lance_table::system_index::mem_wal::new_mem_wal_index_meta;
    use mock_instant::thread_local::MockClock;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    let day = Duration::from_secs(24 * 60 * 60);
    let mut clock = Duration::from_secs(1_700_000_000);
    MockClock::set_system_time(clock);

    let policy = Arc::new(std::sync::Mutex::new(ProxyBackendPolicy::new()));
    let times = Arc::new(std::sync::Mutex::new(HashMap::new()));
    {
        let mut p = policy.lock().unwrap();
        let t_write = times.clone();
        p.set_before_policy(
            "record_time",
            Arc::new(move |op, path| {
                if op.contains("put") || op.contains("copy") || op.contains("rename") {
                    t_write.lock().unwrap().insert(path.clone(), utc_now());
                }
                Ok(())
            }),
        );
        let t_meta = times.clone();
        p.set_obj_meta_policy(
            "apply_time",
            Arc::new(move |_, mut meta| {
                if let Some(ts) = t_meta.lock().unwrap().get(&meta.location) {
                    meta.last_modified = *ts;
                }
                Ok(meta)
            }),
        );
    }

    let store_params = StorageParams {
        backend_wrappers: vec![Arc::new(TestBackendWrapper::new({
            let policy = policy.clone();
            move |inner| Arc::new(ProxyBackend::new(inner, policy.clone()))
        }))],
        ..Default::default()
    };

    let tmp = TempStrDir::default();
    let base_uri = format!("file-object-store://{}", tmp.as_str());
    let mut metadata = HashMap::new();
    metadata.insert(MANAGED_BLOBS_META_KEY.to_string(), "true".to_string());
    let schema = Arc::new(arrow_schema::Schema::new_with_metadata(
        vec![
            Field::new("id", DataType::Int32, false),
            blob_field("blob", true),
        ],
        metadata,
    ));

    let empty = RecordBatch::new_empty(schema.clone());
    let mut base_table = Dataset::write(
        RecordBatchIterator::new(vec![Ok(empty)], schema.clone()),
        &base_uri,
        Some(WriteParams {
            store_params: Some(store_params.clone()),
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    base_table.initialize_mem_wal().execute().await.unwrap();
    let dir_id = base_table
        .mem_wal_index_details()
        .await
        .unwrap()
        .unwrap()
        .dir_id;

    // Plant an ancient orphan well before the first MemWAL write.
    let store = base_table.table_state.storage.clone();
    let base_path = base_table.table_state.base.clone();
    let ancient_orphan_path = base_path.clone().join("_blobs").join("ancient-orphan.blob");
    store.put(&ancient_orphan_path, b"stale").await.unwrap();

    clock += day;
    MockClock::set_system_time(clock);
    let write_time_millis = utc_now().timestamp_millis();

    let shard_id = Uuid::new_v4();
    let writer = base_table
        .mem_wal_writer(
            shard_id,
            ShardWriterConfig {
                shard_id,
                dir_id: dir_id.clone(),
                durable_write: true,
                max_memtable_size: 100 * 1024 * 1024,
                max_memtable_rows: 10_000,
                ..Default::default()
            },
        )
        .await
        .unwrap();

    // Put a large managed blob (128 KiB) + an inline blob ("hi") + a null blob.
    let large_payload = vec![b'z'; 128 * 1024];
    let mut blobs = BlobArrayBuilder::new(3);
    blobs.push_bytes(&large_payload).unwrap();
    blobs.push_bytes(b"hi").unwrap();
    blobs.push_null().unwrap();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            blobs.finish().unwrap(),
        ],
    )
    .unwrap();
    writer.put(vec![batch]).await.unwrap();

    // Managed blob lives directly at `{base}/_blobs/{uuid}.blob`,
    // with no sidecars or `blobs_1` dir under the shard directory.
    let live_blobs: Vec<_> = blob_sidecars(store.as_ref(), &base_path)
        .await
        .into_iter()
        .filter(|p| p != &ancient_orphan_path)
        .collect();
    assert_eq!(live_blobs.len(), 1);
    let live_blob_path = live_blobs[0].clone();
    let live_rel_path: Path = live_blob_path
        .prefix_match(&base_path)
        .expect("live blob under base_path")
        .collect();
    let rel_parts: Vec<_> = live_rel_path.parts().collect();
    assert_eq!(
        rel_parts.len(),
        2,
        "expected flat _blobs/<uuid>.blob: {live_rel_path}"
    );
    assert_eq!(rel_parts[0].as_ref(), "_blobs");
    assert!(
        rel_parts[1]
            .as_ref()
            .strip_suffix(".blob")
            .is_some_and(|stem| Uuid::parse_str(stem).is_ok()),
        "expected UUID filename under _blobs/: {live_rel_path}"
    );
    assert!(
        blob_sidecars(
            store.as_ref(),
            &shard_base_path(&base_path, &dir_id, &shard_id)
        )
        .await
        .is_empty()
    );

    // Plant a crashed-put orphan created at the same time as the live MemWAL write.
    let crashed_orphan_path = base_path.clone().join("_blobs").join("crashed-put.blob");
    store.put(&crashed_orphan_path, b"crashed").await.unwrap();

    // Assert zero SSTable reads and at most one O(1) WAL `HEAD` probe
    // (`get_opts` with `head = true`) during cleanup_old_versions.
    let sstable_reads = Arc::new(AtomicUsize::new(0));
    let wal_probes = Arc::new(AtomicUsize::new(0));
    let sstable_reads_cb = sstable_reads.clone();
    let wal_probes_cb = wal_probes.clone();
    policy.lock().unwrap().set_before_policy(
        "count_cleanup_mem_wal_gets",
        Arc::new(move |op, path| {
            if op.contains("get") {
                if path.as_ref().contains("_gen_") {
                    sstable_reads_cb.fetch_add(1, Ordering::SeqCst);
                } else if path.as_ref().contains("/wal/") {
                    wal_probes_cb.fetch_add(1, Ordering::SeqCst);
                }
            }
            Ok(())
        }),
    );

    // Advance 10 days: active unflushed WAL protects `live_blob_path` and
    // `crashed_orphan_path` even with `delete_unverified = true`, while
    // `ancient_orphan_path` (older than watermark) is reclaimed.
    clock += 10 * day;
    MockClock::set_system_time(clock);
    let stats = cleanup_old_versions(
        &base_table,
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .delete_unverified(true)
            .build(),
    )
    .await
    .unwrap();
    assert_eq!(sstable_reads.load(Ordering::SeqCst), 0);
    assert_eq!(wal_probes.load(Ordering::SeqCst), 1);
    assert_eq!(stats.data_files_removed, 1);
    assert!(store.exists(&live_blob_path).await.unwrap());
    assert!(store.exists(&crashed_orphan_path).await.unwrap());
    assert!(!store.exists(&ancient_orphan_path).await.unwrap());

    // Close the writer (which flushes the memtable to an SSTable) and verify
    // `blob_bytes` and `oldest_write_millis` are recorded on `SsTable`.
    let manifest_store = writer.manifest_store();
    let epoch = writer.epoch();
    writer.close().await.unwrap();
    let manifest = manifest_store.refresh_latest().await.unwrap().unwrap();
    assert_eq!(manifest.sstables.len(), 1);
    let sstable_meta = &manifest.sstables[0];
    assert_eq!(sstable_meta.blob_bytes, Some(large_payload.len() as u64));
    assert_eq!(sstable_meta.oldest_write_millis, Some(write_time_millis));

    // Cleanup still protects `live_blob_path` while the SSTable is live — with zero SSTable reads.
    sstable_reads.store(0, Ordering::SeqCst);
    wal_probes.store(0, Ordering::SeqCst);
    let stats = cleanup_old_versions(
        &base_table,
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .delete_unverified(true)
            .build(),
    )
    .await
    .unwrap();
    assert_eq!(sstable_reads.load(Ordering::SeqCst), 0);
    assert!(wal_probes.load(Ordering::SeqCst) <= 1);
    assert_eq!(stats.data_files_removed, 0);
    assert!(store.exists(&live_blob_path).await.unwrap());
    assert!(store.exists(&crashed_orphan_path).await.unwrap());
    policy
        .lock()
        .unwrap()
        .clear_before_policy("count_cleanup_mem_wal_gets");

    // Compact the SSTable into the base table via `prepare_blob_descriptors_for_target`
    // + `merge_insert`, asserting ZERO GET/PUT requests against the managed blob!
    let sstable_full_uri = sstable_uri(&base_uri, &dir_id, &shard_id, &sstable_meta.path);
    let sstable = Arc::new(
        crate::dataset::builder::DatasetBuilder::from_uri(&sstable_full_uri)
            .with_session(base_table.session())
            .with_store_params(store_params.clone())
            .load()
            .await
            .unwrap(),
    );

    let blob_io = Arc::new(AtomicUsize::new(0));
    let blob_io_ref = blob_io.clone();
    let watched_path = live_blob_path.clone();
    policy.lock().unwrap().set_before_policy(
        "count_compaction_blob_io",
        Arc::new(move |_op, path| {
            if *path == watched_path {
                blob_io_ref.fetch_add(1, Ordering::SeqCst);
            }
            Ok(())
        }),
    );

    let mut scan = sstable.scan();
    scan.project(&["id", "blob"]).unwrap().with_row_address();
    let descriptor_batch = scan.try_into_batch().await.unwrap();
    let prepared = crate::dataset::prepare_blob_descriptors_for_target(
        &sstable,
        &base_table,
        descriptor_batch,
        false,
    )
    .await
    .unwrap();
    let prepared_schema = prepared.schema();
    let mut merge_builder =
        MergeInsertBuilder::try_new(Arc::new(base_table), vec!["id".to_string()]).unwrap();
    merge_builder
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll);
    let (merged, merge_stats) = merge_builder
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new(
            vec![Ok(prepared)],
            prepared_schema,
        ))
        .await
        .unwrap();
    assert_eq!(merge_stats.num_inserted_rows, 3);
    assert_eq!(
        blob_io.load(Ordering::SeqCst),
        0,
        "compacting SSTable into base table must adopt managed blob without reading or writing it"
    );
    policy
        .lock()
        .unwrap()
        .clear_before_policy("count_compaction_blob_io");

    // Record compaction progress on `__lance_mem_wal` and drop SSTable from shard.
    let mut details = merged.mem_wal_index_details().await.unwrap().unwrap();
    details
        .compacted_sstables
        .push(CompactedSsTable::new(shard_id, sstable_meta.generation));
    let read_version = merged.manifest().version;
    let existing_indices = crate::index::loading::load_all_indices(&merged)
        .await
        .unwrap();
    let old_mem_wal: Vec<_> = existing_indices
        .iter()
        .filter(|idx| idx.name == lance_table::system_index::mem_wal::MEM_WAL_INDEX_NAME)
        .cloned()
        .collect();
    let tx = Transaction::new(
        read_version,
        Operation::CreateIndex {
            new_indices: vec![new_mem_wal_index_meta(read_version, details).unwrap()],
            removed_indices: old_mem_wal,
        },
        None,
    );
    let mut merged = CommitBuilder::new(merged).execute(tx).await.unwrap();

    drop(sstable);
    manifest_store
        .commit_update(epoch, |m| {
            let mut next = m.clone();
            next.version = m.version + 1;
            next.status = ShardStatus::Sealed;
            next.sstables.clear();
            next
        })
        .await
        .unwrap();
    let sstable_dir = sstable_path(
        &base_path,
        &dir_id,
        &shard_id,
        sstable_meta.path.split("_gen_").next().unwrap(),
        sstable_meta.generation,
    );
    store.remove_dir_all(sstable_dir).await.unwrap();

    // Now that gen_1 is compacted and clock is >7d past `crashed_orphan_path`,
    // cleanup reclaims `crashed_orphan_path` while base manifest keeps `live_blob_path`.
    let stats = cleanup_old_versions(
        &merged,
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .delete_unverified(false)
            .build(),
    )
    .await
    .unwrap();
    assert_eq!(stats.data_files_removed, 1);
    assert!(!store.exists(&crashed_orphan_path).await.unwrap());
    assert!(store.exists(&live_blob_path).await.unwrap());

    // Base table reads back all blobs cleanly.
    let mut base_scan = merged.scan();
    base_scan.blob_handling(BlobHandling::AllBinary);
    let base_batch = base_scan.try_into_batch().await.unwrap();
    assert_eq!(base_batch.num_rows(), 3);
    let base_blobs = base_batch["blob"].as_binary::<i64>();
    assert_eq!(base_blobs.value(0), large_payload.as_slice());
    assert_eq!(base_blobs.value(1), b"hi");
    assert!(base_blobs.is_null(2));

    // Delete all rows from the base table so the fragment is dropped, then run
    // cleanup: the managed blob is finally reclaimed by standard `cleanup_old_versions`.
    merged.delete("true").await.unwrap();
    let stats = cleanup_old_versions(
        &merged,
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now() + TimeDelta::seconds(1))
            .build(),
    )
    .await
    .unwrap();
    assert!(stats.data_files_removed >= 1);
    assert!(!store.exists(&live_blob_path).await.unwrap());
}

/// A stall between payload upload and WAL persistence must not let default
/// cleanup reclaim the payload, before or after a replay flushes it.
#[rstest]
#[case::unflushed_wal(false)]
#[case::replayed_sstable(true)]
#[tokio::test]
async fn test_delayed_wal_keeps_acknowledged_blob(#[case] replayed: bool) {
    use crate::dataset::WriteParams;
    use crate::dataset::cleanup::CleanupPolicyBuilder;
    use crate::dataset::mem_wal::DatasetMemWalExt;
    use crate::utils::temporal::utc_now;
    use arrow_array::RecordBatchIterator;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_file::version::LanceFileVersion;
    use lance_io::storage::StorageParams;
    use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy, TestBackendWrapper};
    use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
    use mock_instant::thread_local::MockClock;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    let start = Duration::from_secs(1_700_000_000);
    MockClock::set_system_time(start);
    // Date objects by the mocked clock, and stall six minutes before the WAL PUT.
    let policy = Arc::new(Mutex::new(ProxyBackendPolicy::new()));
    let times = Arc::new(Mutex::new(HashMap::new()));
    let delay_wal = Arc::new(AtomicBool::new(false));
    {
        let (times, delay_wal) = (times.clone(), delay_wal.clone());
        policy.lock().unwrap().set_before_policy(
            "date_writes",
            Arc::new(move |op, path| {
                if op.contains("put") || op.contains("copy") || op.contains("rename") {
                    if path.as_ref().contains("/wal/") && delay_wal.swap(false, Ordering::SeqCst) {
                        MockClock::set_system_time(start + Duration::from_secs(6 * 60));
                    }
                    times.lock().unwrap().insert(path.clone(), utc_now());
                }
                Ok(())
            }),
        );
    }
    {
        let times = times.clone();
        policy.lock().unwrap().set_obj_meta_policy(
            "stored_times",
            Arc::new(move |_, mut meta| {
                if let Some(ts) = times.lock().unwrap().get(&meta.location) {
                    meta.last_modified = *ts;
                }
                Ok(meta)
            }),
        );
    }
    let tmp = TempStrDir::default();
    let batch = create_blob_v2_batch(1, &[BlobTestValue::Bytes(b"durable-payload".to_vec())]);
    let schema = Arc::new(
        batch
            .schema()
            .as_ref()
            .clone()
            .with_metadata(HashMap::from([(
                MANAGED_BLOBS_META_KEY.to_string(),
                "true".to_string(),
            )])),
    );
    let batch = RecordBatch::try_new(schema.clone(), batch.columns().to_vec()).unwrap();
    let mut base = Dataset::write(
        RecordBatchIterator::new([Ok(RecordBatch::new_empty(schema.clone()))], schema),
        &format!("file-object-store://{}", tmp.as_str()),
        Some(WriteParams {
            store_params: Some(StorageParams {
                backend_wrappers: vec![Arc::new(TestBackendWrapper::new(move |inner| {
                    Arc::new(ProxyBackend::new(inner, policy.clone()))
                }))],
                ..Default::default()
            }),
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    base.initialize_mem_wal().execute().await.unwrap();
    let shard = Uuid::new_v4();
    let config = ShardWriterConfig {
        shard_id: shard,
        durable_write: true,
        ..Default::default()
    };
    let writer = open_dataset_writer(&base, config.clone()).await;
    delay_wal.store(true, Ordering::SeqCst);
    writer.put(vec![batch]).await.unwrap();
    assert!(!delay_wal.load(Ordering::SeqCst), "the WAL PUT must stall");
    let store = base.table_state.storage.clone();
    let payloads = blob_sidecars(&store, &base.table_state.base).await;
    let [payload] = payloads.as_slice() else {
        panic!("expected one payload, got {payloads:?}");
    };
    writer.abort().await.unwrap();
    drop(writer);
    if replayed {
        let successor = open_dataset_writer(&base, config).await;
        successor.close().await.unwrap();
    }

    MockClock::set_system_time(start + Duration::from_secs(12 * 24 * 60 * 60));
    base.cleanup(CleanupPolicyBuilder::default().build())
        .execute()
        .await
        .unwrap();
    assert!(
        store.exists(payload).await.unwrap(),
        "live MemWAL blob was deleted"
    );
}

mod lsm_read {
    use super::*;
    use crate::dataset::mem_wal::scanner::{
        LsmDataSourceCollector, LsmPointLookupPlanner, LsmScanner, sstable_cache::RunOnOpen,
    };
    use crate::dataset::{
        WriteParams,
        mem_wal::{DatasetMemWalExt, util::sstable_uri},
    };
    use arrow_array::RecordBatchIterator;
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::Field;
    use datafusion::common::ScalarValue;
    use lance_arrow::RecordBatchExt;
    use lance_file::version::LanceFileVersion::V2_2;
    use lance_index::scalar::FullTextSearchQuery;

    const COLS: [&str; 4] = ["id", "blob", "meta", "blobs"];
    const SHARD: Uuid = Uuid::from_u128(1);

    fn k(i: i32) -> ScalarValue {
        ScalarValue::Int32(Some(i))
    }

    fn fts_q() -> FullTextSearchQuery {
        FullTextSearchQuery::new("apple".into())
            .with_column("txt".into())
            .unwrap()
    }

    fn blob_batch(id: i32, rows: &[&str]) -> RecordBatch {
        let to_v = |s: &&str| match *s {
            "" => BlobTestValue::Null,
            v => BlobTestValue::Bytes(v.into()),
        };
        let b = create_blob_v2_batch(id, &rows.iter().map(to_v).collect::<Vec<_>>());
        let (bf, bc) = (b.schema().field(1).clone(), b.column(1).clone());
        let inner = Arc::new(bf.clone().with_name("inner"));
        let item = Arc::new(bf.with_name("item"));
        let meta = StructArray::new(vec![inner.clone()].into(), vec![bc.clone()], None);
        let offs = OffsetBuffer::from_lengths(std::iter::repeat_n(1, rows.len()));
        let blobs = ListArray::new(item.clone(), offs, bc, None);
        let txt = StringArray::from_iter_values(rows.iter().copied());
        let (mut fs, mut cs) = (b.schema().fields().to_vec(), b.columns().to_vec());
        let mt = DataType::Struct(vec![inner].into());
        fs.push(Arc::new(Field::new("meta", mt, true)));
        fs.push(Arc::new(Field::new("blobs", DataType::List(item), true)));
        fs.push(Arc::new(Field::new("txt", DataType::Utf8, true)));
        cs.extend([Arc::new(meta) as ArrayRef, Arc::new(blobs), Arc::new(txt)]);
        RecordBatch::try_new(Arc::new(ArrowSchema::new(fs)), cs).unwrap()
    }

    type ScanFn = Box<dyn Fn(&[&str]) -> LsmScanner + Send>;

    async fn open_ds(rows: &[&str]) -> (tempfile::TempDir, Arc<Dataset>, String) {
        let (tmp, seed) = (tempfile::tempdir().unwrap(), blob_batch(1, rows));
        let uri = format!("file://{}/base", tmp.path().display());
        let sc = seed.schema();
        let p = WriteParams {
            data_storage_version: Some(V2_2),
            ..Default::default()
        };
        let rdr = RecordBatchIterator::new([Ok(seed)], sc);
        let mut ds = Box::pin(Dataset::write(rdr, &uri, Some(p))).await.unwrap();
        ds.initialize_mem_wal().unsharded().execute().await.unwrap();
        let dir = ds.mem_wal_index_details().await.unwrap().unwrap().dir_id;
        (tmp, Arc::new(ds), dir)
    }

    async fn put(ds: &Dataset, id: i32, rows: &[&str]) -> ShardWriter {
        let b = ds.mem_wal_writer_builder(SHARD);
        let w = b.with_max_wal_buffer_size(1).open().await.unwrap();
        w.put(vec![blob_batch(id, rows)]).await.unwrap();
        w
    }

    async fn readers(
        ds: &Arc<Dataset>,
        dir: &str,
        w: &ShardWriter,
    ) -> (ScanFn, LsmPointLookupPlanner, Arc<RunOnOpen>) {
        let (ds, dir) = (ds.clone(), dir.to_string());
        let snaps = ds.mem_wal_shard_snapshots().await.unwrap();
        let mem = w.in_memory_memtable_refs().await.unwrap();
        let col = LsmDataSourceCollector::new(ds.clone(), snaps.clone())
            .with_mem_wal_dir_id(&dir)
            .with_in_memory_memtables(SHARD, mem.clone());
        let sc = Arc::new(ArrowSchema::from(ds.schema()));
        let id = Arc::new(arrow_schema_with_field_ids(ds.schema()));
        let c = Arc::new(RunOnOpen::new(1, || {}));
        let p = LsmPointLookupPlanner::new(col, vec!["id".into()], sc).unwrap();
        let p = p.with_identity_schema(id).with_sstable_cache(c.clone());
        let lsm: ScanFn = Box::new(move |cols| {
            LsmScanner::new(ds.clone(), snaps.clone(), vec!["id".into()])
                .with_mem_wal_dir_id(&dir)
                .with_in_memory_memtables(SHARD, mem.clone())
                .project(cols)
                .unwrap()
        });
        (lsm, p, c)
    }

    async fn scan_ds(ds: &Arc<Dataset>, dir: &str, sst: Option<usize>, pred: &str) -> RecordBatch {
        let mut ds = ds.clone();
        if let Some(i) = sst {
            let sn = ds.mem_wal_shard_snapshot(SHARD).await.unwrap();
            let p = &sn.as_ref().unwrap().sstables[i].path;
            let u = sstable_uri(ds.uri(), dir, &SHARD, p);
            let b = sstable_dataset_builder(&u, Some(ds.session()), None);
            ds = Arc::new(Box::pin(b.load()).await.unwrap());
        }
        let mut s = ds.scan();
        s.project(&COLS).unwrap().filter(pred).unwrap();
        let b = Box::pin(s.try_into_batch()).await.unwrap();
        b.sort_by_column(0, None).unwrap()
    }

    async fn go(s: Result<LsmScanner>) -> RecordBatch {
        let s = s.unwrap();
        Box::pin(s.try_into_batch()).await.unwrap()
    }

    fn not_sup<T: std::fmt::Debug>(r: Result<T>) {
        assert!(matches!(r.unwrap_err(), Error::NotSupported { .. }));
    }

    fn eq_ds(a: &RecordBatch, e: &RecordBatch, extra: usize) {
        let a = a.sort_by_column(0, None).unwrap();
        let n = e.num_columns();
        assert_eq!(a.num_columns(), n + extra);
        assert_eq!(&a.schema().fields()[..n], &e.schema().fields()[..]);
        assert_eq!(&a.columns()[..n], e.columns());
    }

    #[tokio::test]
    async fn test_lsm_blob_v2_reads_match_dataset_scan() {
        let (_tmp, ds, dir) = open_ds(&["apple 1111", "other 2222", "short"]).await;
        let b_all = scan_ds(&ds, &dir, None, "id > 0").await;
        let base_s = LsmScanner::latest(ds.clone()).await.unwrap();
        eq_ds(&go(base_s.project(&COLS)).await, &b_all, 0);

        put(&ds, 4, &["apple 4444"]).await.close().await.unwrap();
        let w = put(&ds, 5, &["apple 5555", ""]).await;
        w.delete(vec![id_only_keys(&[2])]).await.unwrap();

        let (lsm, p, cache) = readers(&ds, &dir, &w).await;
        let all = go(Ok(lsm(&COLS))).await;
        let fb = go(lsm(&COLS).filter("blob.size > 5")).await;
        let fm = go(lsm(&COLS).filter("meta.inner.size > 5")).await;
        let fts = go(lsm(&COLS).full_text_search(fts_q())).await;
        let q = Float32Array::from(vec![0.0, 1.0]);
        let vec_b = go(lsm(&COLS).nearest("vector", &q, 3)).await;

        let pr_v = COLS.map(String::from);
        let pr = Some(pr_v.as_slice());
        let h5 = p.lookup(&[k(5)], pr).await.unwrap().unwrap();
        assert!(p.lookup(&[k(2)], pr).await.unwrap().is_none());
        let m5 = p.lookup_many(&[k(5), k(2)], pr).await.unwrap();
        assert!(!cache.has_run(), "active lookup must stay on fast path");
        let h1 = p.lookup(&[k(1)], pr).await.unwrap().unwrap();
        let many = p.lookup_many(&[k(1), k(2), k(4), k(5)], pr).await.unwrap();
        assert!(cache.has_run());
        drop((lsm, p));
        w.close().await.unwrap();

        let (b1, b3) = (b_all.slice(0, 1), b_all.slice(2, 1));
        let g0 = scan_ds(&ds, &dir, Some(0), "id > 0").await;
        let g1 = scan_ds(&ds, &dir, Some(1), "id >= 5").await;
        let (g1_5, sc) = (g1.slice(0, 1), b1.schema());
        let exp_all = arrow_select::concat::concat_batches(&sc, [&b1, &b3, &g0, &g1]).unwrap();
        let e145 = arrow_select::concat::concat_batches(&sc, [&b1, &g0, &g1_5]).unwrap();
        eq_ds(&all, &exp_all, 0);
        for b in [&fb, &fm, &many] {
            eq_ds(b, &e145, 0);
        }
        for (a, e) in [(&h1, &b1), (&h5, &g1_5), (&m5, &g1_5)] {
            eq_ds(a, e, 0);
        }
        eq_ds(&fts, &e145, 1);
        eq_ds(&vec_b, &e145, 1);
    }

    #[tokio::test]
    async fn test_lsm_blob_v2_refuses_descriptor_subfield_projection() {
        let (_tmp, ds, dir) = open_ds(&["apple 1111"]).await;
        put(&ds, 3, &["apple 3333"]).await.close().await.unwrap();
        let w = put(&ds, 1, &["apple 2222", "apple 4444"]).await;
        let (lsm, lp, cache) = readers(&ds, &dir, &w).await;
        let b = ["id", "blob.size"];
        let q = Float32Array::from(vec![0.0, 1.0]);
        for s in [
            Ok(lsm(&b)),
            Ok(lsm(&["id", "meta.inner.kind"])),
            Ok(lsm(&["id", "blobs.item.size"])),
            lsm(&b).nearest("vector", &q, 1),
            lsm(&b).full_text_search(fts_q()),
        ] {
            let s = s.unwrap();
            not_sup(Box::pin(s.try_into_batch()).await);
        }

        let bad = b.map(String::from);
        let p = Some(bad.as_slice());
        assert!(lp.lookup(&[k(1)], None).await.unwrap().is_some());
        not_sup(lp.lookup(&[k(1)], p).await);
        not_sup(lp.lookup_many(&[k(1), k(2)], p).await);
        let km = [vec![k(1)], vec![k(2)]];
        not_sup(lp.lookup_many_keep_tombstone(&km, p).await);
        assert!(!cache.has_run(), "active lookup must stay on fast path");
        drop((lsm, lp));
        w.close().await.unwrap();
    }
}
