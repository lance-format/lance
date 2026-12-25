// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Blob v2 payload preparation and replay through writer state.

use super::super::*;
use crate::Dataset;
use crate::blob::blob_v2_layout;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::mem_wal::test_util::failing_memory_store;
use crate::dataset::mem_wal::wal::WalTailer;
use crate::dataset::mem_wal::write::test_support::*;
use arrow_array::types::Int8Type;
use arrow_array::{
    Array, ArrayRef, DictionaryArray, Float32Array, StructArray, UInt8Array, UInt32Array,
};
use lance_arrow::FixedSizeListArrayExt;
use lance_core::datatypes::{BlobKind, BlobV2Layout};
use rstest::rstest;

mod recovery;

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
    let target = entry.target.unwrap();
    let data_dir = target
        .generation_path(&base_path, "", &shard_id)
        .join(DATA_DIR);
    let sidecars = blob_sidecars(store.as_ref(), &data_dir).await;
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

    let target = entry.target.unwrap();
    let data_dir = target
        .generation_path(&base_path, "", &shard_id)
        .join(DATA_DIR);
    let sidecars = blob_sidecars(store.as_ref(), &data_dir).await;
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

/// A payload that fails to upload, whether into the shared pack or into its
/// own object in the background, keeps its descriptors out of the WAL.
#[rstest]
#[case::packed(b"first")]
#[case::dedicated(b"dedicated data")]
#[tokio::test]
async fn test_failed_shared_blob_pack_retry_cannot_enter_wal(#[case] payload: &[u8]) {
    let (store, base_path, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let batch = create_blob_v2_batch(0, &[BlobTestValue::Bytes(payload.to_vec())]);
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

    // A dedicated payload uploads in the background, so fail it before the put.
    controls.fail_blob_puts(1);
    let (_, watcher) = writer.put_no_wait(vec![batch]).await.unwrap();
    let batch_store = match &writer.mode {
        WriterMode::MemTable { state, .. } => state.read().await.memtable.batch_store(),
        WriterMode::WalOnly { .. } => unreachable!(),
    };
    let source = WalFlushSource::BatchStore {
        batch_store: batch_store.clone(),
    };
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
    let data_dir = batch_store
        .target()
        .unwrap()
        .generation_path(&base_path, "", &shard_id)
        .join(DATA_DIR);
    assert!(blob_sidecars(store.as_ref(), &data_dir).await.is_empty());
}

/// Puts keep spilling payloads while a WAL flush completes the packs they
/// would otherwise wait on, and a flush abandoned mid-finish keeps every later
/// flush from appending descriptors whose payloads it may never have finished.
#[tokio::test]
async fn test_puts_proceed_while_blob_packs_finish() {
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
    let batch = |id: i32, payload: &[u8]| {
        with_small_pack(create_blob_v2_batch(
            id,
            &[BlobTestValue::Bytes(payload.to_vec())],
        ))
    };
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
        batch(0, b"first").schema(),
        vec![],
    )
    .await
    .unwrap();
    let put_promptly = async |batch: RecordBatch| {
        tokio::time::timeout(Duration::from_secs(10), writer.put_no_wait(vec![batch]))
            .await
            .expect("put waited on a pack upload")
            .unwrap()
            .1
            .unwrap()
    };

    let first = put_promptly(batch(0, b"first")).await;
    controls.set_block_blob_puts(true);
    // The second payload fills the pack. It is left for the WAL flush to
    // complete rather than completed under the lock.
    let second = put_promptly(batch(1, b"later")).await;
    assert_eq!(controls.blob_attempts(), 0);

    let batch_store = match &writer.mode {
        WriterMode::MemTable { state, .. } => state.read().await.memtable.batch_store(),
        WriterMode::WalOnly { .. } => unreachable!(),
    };
    let source = WalFlushSource::BatchStore {
        batch_store: batch_store.clone(),
    };
    // Boxed, so dropping it abandons the flush mid-finish.
    let mut flush = Box::pin(writer.wal_flusher.flush(&source, 2));
    while controls.blob_attempts() == 0 {
        assert!(
            tokio::time::timeout(Duration::from_millis(5), &mut flush)
                .await
                .is_err()
        );
    }
    let third = put_promptly(batch(2, b"third")).await;

    drop(flush);
    controls.set_block_blob_puts(false);
    let error = writer.wal_flusher.flush(&source, 3).await.unwrap_err();
    assert!(error.to_string().contains("abandoned"), "{error}");
    for mut watcher in [first, second, third] {
        assert!(watcher.wait().await.is_err());
    }
    assert!(
        WalTailer::new(store.clone(), base_path.clone(), "", shard_id)
            .read_entry(1)
            .await
            .unwrap()
            .is_none()
    );
    let data_dir = batch_store
        .target()
        .unwrap()
        .generation_path(&base_path, "", &shard_id)
        .join(DATA_DIR);
    assert!(blob_sidecars(store.as_ref(), &data_dir).await.is_empty());
}

/// A crash while a WAL flush completes its detached pack leaves only entries
/// whose payloads were complete: replay restores them and nothing after.
#[tokio::test]
async fn test_crash_during_blob_pack_finish_replays_only_complete_entries() {
    let (store, base_path, controls) = failing_memory_store().await;
    let shard_id = Uuid::new_v4();
    let config = ShardWriterConfig {
        shard_id,
        durable_write: true,
        max_wal_buffer_size: usize::MAX,
        max_wal_flush_interval: Some(Duration::from_secs(60)),
        ..Default::default()
    };
    let batch = |id: i32, payload: &[u8]| {
        create_blob_v2_batch(id, &[BlobTestValue::Bytes(payload.to_vec())])
    };
    let schema = batch(0, b"first").schema();
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        "memory://".to_string(),
        config.clone(),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();
    let (_, durable) = writer.put_no_wait(vec![batch(0, b"first")]).await.unwrap();
    let batch_store = match &writer.mode {
        WriterMode::MemTable { state, .. } => state.read().await.memtable.batch_store(),
        WriterMode::WalOnly { .. } => unreachable!(),
    };
    let source = WalFlushSource::BatchStore {
        batch_store: batch_store.clone(),
    };
    writer.wal_flusher.flush(&source, 1).await.unwrap();
    durable.unwrap().wait().await.unwrap();

    // Neither the next pack nor the background dedicated upload completes.
    let attempts = controls.blob_attempts();
    controls.set_block_blob_puts(true);
    writer
        .put_no_wait(vec![batch(1, b"later"), batch(2, b"dedicated data")])
        .await
        .unwrap();
    // Boxed, so dropping it abandons the flush mid-finish.
    let mut flush = Box::pin(writer.wal_flusher.flush(&source, 3));
    while controls.blob_attempts() < attempts + 2 {
        assert!(
            tokio::time::timeout(Duration::from_millis(5), &mut flush)
                .await
                .is_err()
        );
    }
    writer.put_no_wait(vec![batch(3, b"third")]).await.unwrap();
    // Crash: the flush and the writer stop without completing anything.
    drop(flush);
    drop(writer);
    controls.set_block_blob_puts(false);

    let tailer = WalTailer::new(store.clone(), base_path.clone(), "", shard_id);
    assert_eq!(
        tailer.read_entry(1).await.unwrap().unwrap().batches.len(),
        1
    );
    assert!(tailer.read_entry(2).await.unwrap().is_none());
    // Only the first entry's pack is complete; the detached writes never landed.
    let data_dir = batch_store
        .target()
        .unwrap()
        .generation_path(&base_path, "", &shard_id)
        .join(DATA_DIR);
    let sidecars = blob_sidecars(store.as_ref(), &data_dir).await;
    assert_eq!(sidecars.len(), 1);
    let payload = store
        .read_object(&sidecars[0])
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(payload.as_ref(), b"first");

    let reopened = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        "memory://".to_string(),
        config,
        schema,
        vec![],
    )
    .await
    .unwrap();
    assert_eq!(reopened.memtable_stats().await.unwrap().row_count, 1);
    reopened.close().await.unwrap();
}

/// Background dedicated uploads take a permit before copying their payload,
/// so at most the store's I/O parallelism of them hold memory at once, and a
/// put past that waits for one to finish.
#[tokio::test]
async fn test_background_dedicated_uploads_are_bounded() {
    let (store, base_path, controls) = failing_memory_store().await;
    let parallelism = store.io_parallelism();
    let payloads = (0..parallelism + 3)
        .map(|i| BlobTestValue::Bytes(format!("dedicated payload {i:04}").into_bytes()))
        .collect::<Vec<_>>();
    let batch = create_blob_v2_batch(0, &payloads);
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        "memory://".to_string(),
        ShardWriterConfig {
            shard_id: Uuid::new_v4(),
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

    controls.set_block_blob_puts(true);
    let put = writer.put_no_wait(vec![batch]);
    tokio::pin!(put);
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while controls.blob_attempts() < parallelism {
        assert!(
            std::time::Instant::now() < deadline,
            "uploads never started"
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(5), &mut put)
                .await
                .is_err()
        );
    }
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut put)
            .await
            .is_err(),
        "a put past the bound must wait for an upload slot"
    );
    assert_eq!(controls.blob_attempts(), parallelism);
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
    let generation = Dataset::open(&format!(
        "{}/_mem_wal/{}/{}",
        base_uri, config.shard_id, manifest.sstables[0].path
    ))
    .await
    .unwrap();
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

#[rstest]
#[case::unmaterialized(None, false)]
#[case::data_file_only(Some("_gen_1/_versions/"), false)]
#[case::materialized(Some("_gen_1/bloom_filter.bin"), true)]
#[tokio::test]
async fn test_blob_v2_target_is_reused_across_replay_and_flush(
    #[case] fail_under: Option<&str>,
    #[case] has_manifest: bool,
) {
    use crate::dataset::mem_wal::test_util::observable_store_params;
    use lance_io::object_store::ObjectStoreRegistry;

    let (_, _, base_uri, _temp_dir) = create_local_store().await;
    let (params, controls) = observable_store_params();
    let (store, base_path) = ObjectStore::from_uri_and_params(
        Arc::new(ObjectStoreRegistry::default()),
        &base_uri,
        &params,
    )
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

    let (target, sidecars_before, data_file_before) = {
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

        let (target, row_bytes) = match &writer.mode {
            WriterMode::MemTable { state, .. } => {
                let state = state.read().await;
                (
                    state.memtable.target().unwrap().clone(),
                    state.memtable.batch_store().row_bytes(),
                )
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
            assert_eq!(entry.target.as_ref(), Some(&target));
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
        assert_eq!(kinds.value(2), BlobKind::Packed as u8);
        assert_eq!(kinds.value(3), BlobKind::Packed as u8);
        assert_eq!(blob_ids.value(2), blob_ids.value(3));
        assert_eq!(kinds.value(4), BlobKind::Dedicated as u8);
        assert_eq!(kinds.value(5), BlobKind::Inline as u8);
        assert!(descriptions.is_null(6));
        assert_eq!(kinds.value(7), BlobKind::External as u8);
        assert_eq!(kinds.value(8), BlobKind::Packed as u8);
        assert_ne!(blob_ids.value(2), blob_ids.value(8));

        let mut point_lookup = writer.scan().await.unwrap();
        point_lookup.filter("id = 0").unwrap();
        let point_lookup = point_lookup.try_into_batch().await.unwrap();
        assert_eq!(point_lookup.num_rows(), 1);
        assert_eq!(
            blob_v2_layout(point_lookup.schema().field(1)),
            Some(BlobV2Layout::Descriptor)
        );

        let data_dir = target
            .generation_path(&base_path, "", &shard_id)
            .join(DATA_DIR);
        let sidecars = blob_sidecars(store.as_ref(), &data_dir).await;
        assert_eq!(sidecars.len(), 3, "two packed puts plus one dedicated blob");
        let data_file = if let Some(fail_under) = fail_under {
            controls.fail_writes_under(fail_under);
            assert!(writer.close().await.is_err());
            controls.clear_write_failures();
            let bytes = store
                .read_one_all(&data_dir.join(target.data_file_name.as_str()))
                .await
                .unwrap();
            let uri = format!("{base_uri}/_mem_wal/{shard_id}/{}", target.generation_dir);
            let opened = Dataset::open(&uri).await;
            if has_manifest {
                assert_eq!(opened.unwrap().count_rows(None).await.unwrap(), 9);
            } else {
                assert!(matches!(opened, Err(Error::DatasetNotFound { .. })));
            }
            Some(bytes)
        } else {
            None
        };
        (target, sidecars, data_file)
    };

    // Reopen keeps the predecessor's target available for reads without an
    // eager flush. The lower batch limit also verifies that both the batch
    // store and HNSW storage retain the target's persisted capacity.
    let replay_config = ShardWriterConfig {
        max_memtable_batches: 1,
        ..config
    };
    let writer = ShardWriter::open(
        store.clone(),
        base_path.clone(),
        base_uri.clone(),
        replay_config.clone(),
        schema.clone(),
        index_specs.clone(),
    )
    .await
    .unwrap();
    assert_eq!(writer.memtable_stats().await.unwrap().row_count, 9);
    let replayed_target = match &writer.mode {
        WriterMode::MemTable { state, .. } => state.read().await.memtable.target().unwrap().clone(),
        WriterMode::WalOnly { .. } => unreachable!(),
    };
    assert_eq!(replayed_target, target);
    let manifest = writer.manifest().await.unwrap().unwrap();
    assert!(manifest.sstables.is_empty());

    writer
        .put(vec![create_blob_v2_batch(
            9,
            &[BlobTestValue::Bytes(b"successor".to_vec())],
        )])
        .await
        .unwrap();
    let tailer = WalTailer::new(store.clone(), base_path.clone(), "", shard_id);
    let successor = tailer.read_entry(4).await.unwrap().unwrap().target.unwrap();
    assert_eq!(successor.generation, target.generation + 1);
    assert_ne!(successor.generation_dir, target.generation_dir);
    let data_dir = target
        .generation_path(&base_path, "", &shard_id)
        .join(DATA_DIR);
    assert_eq!(
        blob_sidecars(store.as_ref(), &data_dir).await,
        sidecars_before
    );

    writer.close().await.unwrap();
    let manifest = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 10)
        .latest()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.sstables.len(), 2);
    assert_eq!(manifest.sstables[0].path, target.generation_dir);
    assert_eq!(manifest.sstables[1].path, successor.generation_dir);
    // A freeze can capture the cursor before the WAL handler reports its
    // last position. Replay also checks the entry's published generation.
    assert!((3..=4).contains(&manifest.replay_after_wal_entry_position));

    let generation_uri = format!(
        "{}/_mem_wal/{}/{}",
        base_uri.trim_end_matches('/'),
        shard_id,
        target.generation_dir
    );
    // MemWAL stores this fixture's external payload as an absolute URI.
    let dataset = DatasetBuilder::from_uri(&generation_uri)
        .with_allow_external_blob_outside_bases(true)
        .load()
        .await
        .unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 9);
    let fragment = dataset.get_fragments().pop().unwrap();
    assert_eq!(fragment.metadata().files.len(), 1);
    assert_eq!(fragment.metadata().files[0].path, target.data_file_name);
    if let Some(data_file_before) = data_file_before {
        assert_eq!(
            store
                .read_one_all(&data_dir.clone().join(target.data_file_name.as_str()))
                .await
                .unwrap(),
            data_file_before,
        );
    }
    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap();
    let rows = scan.try_into_batch().await.unwrap();
    let ids = rows
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int32Array>()
        .unwrap();
    assert_eq!(ids.values().as_ref(), &[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    let stored_blobs = Arc::new(dataset)
        .take_blobs_by_indices(&[0, 1, 2, 3, 4, 5, 6, 7, 8], "blob")
        .await
        .unwrap();
    let dedicated = vec![7; 1024 * 1024];
    let expected_blobs: [Option<&[u8]>; 9] = [
        Some(b"abc"),
        Some(b"de"),
        Some(b"12345"),
        Some(b"123456"),
        Some(&dedicated),
        Some(b""),
        None,
        Some(b"external"),
        Some(b"later"),
    ];
    assert_eq!(stored_blobs.len(), expected_blobs.len());
    for (stored, expected) in stored_blobs.into_iter().zip(expected_blobs) {
        let actual = match stored {
            Some(blob) => Some(blob.read().await.unwrap()),
            None => None,
        };
        assert_eq!(actual.as_deref(), expected);
    }

    assert_eq!(
        blob_sidecars(store.as_ref(), &data_dir).await,
        sidecars_before,
        "flush must reuse every sidecar written before replay"
    );
    let successor_uri = format!(
        "{base_uri}/_mem_wal/{shard_id}/{}",
        successor.generation_dir
    );
    let dataset = Arc::new(Dataset::open(&successor_uri).await.unwrap());
    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap();
    let rows = scan.try_into_batch().await.unwrap();
    let ids = rows
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int32Array>()
        .unwrap();
    assert_eq!(ids.values().as_ref(), &[9]);
    let blobs = dataset.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"successor"
    );
    let reopened = ShardWriter::open(
        store,
        base_path,
        base_uri,
        replay_config,
        schema,
        index_specs,
    )
    .await
    .unwrap();
    assert_eq!(reopened.memtable_stats().await.unwrap().row_count, 0);
    reopened.close().await.unwrap();
}

#[tokio::test]
async fn test_replay_refuses_changed_reserved_data_before_manifest() {
    use crate::dataset::mem_wal::test_util::observable_store_params;
    use lance_io::object_store::ObjectStoreRegistry;

    let (_, _, base_uri, _temp_dir) = create_local_store().await;
    let (params, controls) = observable_store_params();
    let (store, base_path) = ObjectStore::from_uri_and_params(
        Arc::new(ObjectStoreRegistry::default()),
        &base_uri,
        &params,
    )
    .await
    .unwrap();
    let batch = create_blob_v2_batch(
        0,
        &[
            BlobTestValue::Bytes(b"abc".to_vec()),
            BlobTestValue::Bytes(b"packed".to_vec()),
        ],
    );
    let schema = batch.schema();
    let shard_id = Uuid::new_v4();
    let config = ShardWriterConfig {
        shard_id,
        durable_write: true,
        max_wal_flush_interval: Some(Duration::from_millis(10)),
        store_params: Some(params),
        ..Default::default()
    };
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
    let first = open().await.unwrap();
    first.put(vec![batch]).await.unwrap();
    let wal = first.wal_flusher.wal_appender().wal_entry_path(1);
    let wal_before = store.read_one_all(&wal).await.unwrap();
    let tailer = WalTailer::new(store.clone(), base_path.clone(), "", shard_id);
    let target = tailer.read_entry(1).await.unwrap().unwrap().target.unwrap();
    let before = first.manifest().await.unwrap().unwrap();
    controls.fail_writes_under("_gen_1/_versions/");
    assert!(first.close().await.is_err());
    controls.clear_write_failures();

    let data_dir = target
        .generation_path(&base_path, "", &shard_id)
        .join(DATA_DIR);
    let file = data_dir.clone().join(target.data_file_name.as_str());
    let mut changed = store.read_one_all(&file).await.unwrap().to_vec();
    changed[0] ^= 1;
    store.put(&file, &changed).await.unwrap();
    let sidecars = blob_sidecars(&store, &data_dir).await;
    assert_eq!(sidecars.len(), 1);
    let sidecar_before = store.read_one_all(&sidecars[0]).await.unwrap();
    let recovered = open().await.unwrap();
    assert_eq!(recovered.memtable_stats().await.unwrap().row_count, 2);
    let error = recovered.close().await.unwrap_err();
    assert!(
        error.to_string().contains("differs from staged file"),
        "{error}"
    );

    let after = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 1)
        .refresh_latest()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(after.current_generation, before.current_generation);
    assert_eq!(
        after.replay_after_wal_entry_position,
        before.replay_after_wal_entry_position
    );
    assert!(after.sstables.is_empty());
    assert_eq!(store.read_one_all(&wal).await.unwrap(), wal_before);
    assert_eq!(store.read_one_all(&file).await.unwrap().as_ref(), changed);
    assert_eq!(blob_sidecars(&store, &data_dir).await, sidecars);
    assert_eq!(
        store.read_one_all(&sidecars[0]).await.unwrap(),
        sidecar_before
    );
    let uri = format!("{base_uri}/_mem_wal/{shard_id}/{}", target.generation_dir);
    assert!(matches!(
        Dataset::open(&uri).await,
        Err(Error::DatasetNotFound { .. })
    ));
}

#[rstest]
#[case::same_index_predecessor_first(true, Some("id_idx"))]
#[case::same_index_successor_first(false, Some("id_idx"))]
#[case::successor_removes_index(false, None)]
#[tokio::test]
async fn test_recovered_blob_generation_fences_late_finalizer(
    #[case] predecessor_first: bool,
    #[case] successor_index: Option<&str>,
) {
    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::mem_wal::scanner::exec::compute_pk_hash_from_scalars;
    use crate::dataset::mem_wal::scanner::{
        LsmDataSourceCollector, LsmPointLookupPlanner, ShardSnapshot,
    };
    use crate::dataset::mem_wal::test_util::observable_store_params;
    use crate::index::DatasetIndexExt;
    use crate::session::Session;
    use arrow_array::RecordBatchIterator;
    use datafusion::common::ScalarValue;
    use lance_core::utils::bloomfilter::sbbf::Sbbf;
    use lance_io::object_store::ObjectStoreRegistry;
    use lance_table::io::commit::ManifestNamingScheme;

    let (_, _, uri, _temp) = create_local_store().await;
    let (first_params, first_controls) = observable_store_params();
    let (next_params, next_controls) = observable_store_params();
    let (first_store, base) = ObjectStore::from_uri_and_params(
        Arc::new(ObjectStoreRegistry::default()),
        &uri,
        &first_params,
    )
    .await
    .unwrap();
    let (next_store, _) = ObjectStore::from_uri_and_params(
        Arc::new(ObjectStoreRegistry::default()),
        &uri,
        &next_params,
    )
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
    let tailer = WalTailer::new(first_store, base.clone(), "", shard_id);
    let target = tailer.read_entry(1).await.unwrap().unwrap().target.unwrap();
    let directory = target.generation_path(&base, "", &shard_id);
    let manifest_path = ManifestNamingScheme::V2.manifest_path(&directory, 2);
    first_controls.hold_write_to(manifest_path.clone());
    let first_fence = first.force_freeze_active().await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while !first_controls.wrote_under(manifest_path.as_ref()) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();

    if predecessor_first {
        next_controls.hold_write_to(manifest_path.clone());
    }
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
    let generation_uri = format!("{uri}/_mem_wal/{shard_id}/{}", target.generation_dir);
    let old_snapshot = if predecessor_first {
        tokio::time::timeout(Duration::from_secs(5), async {
            while !next_controls.wrote_under(manifest_path.as_ref()) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        first_controls.release_sstable_puts();
        assert!(first_fence.wait().await.is_err());
        let old = DatasetBuilder::from_uri(&generation_uri)
            .with_store_params(next_params)
            .with_session(shared_session)
            .load()
            .await
            .unwrap();
        assert_eq!(old.version().version, 2);
        let indices = old.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].name, "id_idx");
        next_controls.release_sstable_puts();
        successor_fence.wait().await.unwrap();
        Some((old, indices[0].uuid))
    } else {
        successor_fence.wait().await.unwrap();
        first_controls.release_sstable_puts();
        assert!(first_fence.wait().await.is_err());
        None
    };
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
    assert_eq!(manifest.sstables[0].path, target.generation_dir);
    let dataset = Arc::new(Dataset::open(&generation_uri).await.unwrap());
    let indices = dataset.load_indices().await.unwrap();
    let names = indices
        .iter()
        .map(|index| index.name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(names, successor_index.into_iter().collect::<Vec<_>>());
    if let Some((old, old_uuid)) = old_snapshot {
        assert_eq!(old.load_indices().await.unwrap()[0].uuid, old_uuid);
        assert_ne!(indices[0].uuid, old_uuid);
        let mut scan = old.scan();
        scan.project(&["id"]).unwrap();
        scan.filter("id = 0").unwrap();
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 1);
    }
    if successor_index.is_some() {
        let mut scan = dataset.scan();
        scan.project(&["id"]).unwrap();
        scan.filter("id = 0").unwrap();
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 1);
    }
    assert_eq!(
        dataset.version().version,
        if predecessor_first { 3 } else { 2 }
    );
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
    let bloom = next_store
        .read_one_all(&directory.join("bloom_filter.bin"))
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
    let collector = LsmDataSourceCollector::new(
        Arc::new(Dataset::open(&uri).await.unwrap()),
        vec![
            ShardSnapshot::new(shard_id)
                .with_current_generation(2)
                .with_sstable(1, target.generation_dir.clone()),
        ],
    );
    let planner = LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema)
        .unwrap()
        .with_bloom_filter(1, Arc::new(bloom));
    assert!(
        planner
            .lookup(&[ScalarValue::Int32(Some(0))], Some(&["id".into()]))
            .await
            .unwrap()
            .is_some()
    );
    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int32Array>()
        .unwrap();
    assert_eq!(ids.values().as_ref(), &[1, 0]);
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

#[tokio::test]
async fn test_recovered_blob_target_requires_freeze_admission_before_delete() {
    #[derive(Debug)]
    struct DenyFreeze;

    #[lance_derive::async_trait]
    impl BackpressureController for DenyFreeze {
        async fn maybe_apply_backpressure(&self, shard: ShardMemory) -> Result<()> {
            assert!(shard.freeze_required());
            Ok(())
        }

        fn may_freeze_memtable(&self) -> bool {
            false
        }
    }

    let (store, base, uri, _temp) = create_local_store().await;
    let batch = create_blob_v2_batch(0, &[BlobTestValue::Bytes(b"packed".to_vec())]);
    let schema = batch.schema();
    let config = ShardWriterConfig {
        shard_id: Uuid::new_v4(),
        durable_write: true,
        max_wal_buffer_size: 1,
        max_wal_flush_interval: Some(Duration::from_millis(10)),
        ..Default::default()
    };
    let writer = ShardWriter::open(
        store.clone(),
        base.clone(),
        uri.clone(),
        config.clone(),
        schema.clone(),
        vec![],
    )
    .await
    .unwrap();
    writer.put(vec![batch.clone()]).await.unwrap();
    drop(writer);
    let successor = ShardWriter::open(
        store,
        base,
        uri,
        config.with_backpressure(Arc::new(DenyFreeze)),
        schema,
        vec![],
    )
    .await
    .unwrap();
    let Err(error) = successor
        .delete_no_wait(vec![batch.project(&[0]).unwrap()])
        .await
    else {
        panic!("delete would append to a recovered target without a freeze");
    };
    assert!(matches!(error, Error::Backpressure { .. }), "{error}");
    assert_eq!(successor.memtable_stats().await.unwrap().row_count, 1);
    assert!(
        successor
            .manifest()
            .await
            .unwrap()
            .unwrap()
            .sstables
            .is_empty()
    );
    successor.close().await.unwrap();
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
        base_uri,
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

    let target = match &writer.mode {
        WriterMode::MemTable { state, .. } => state.read().await.memtable.target().unwrap().clone(),
        WriterMode::WalOnly { .. } => unreachable!(),
    };
    let data_dir = target
        .generation_path(&base_path, "", &shard_id)
        .join(DATA_DIR);
    assert!(blob_sidecars(store.as_ref(), &data_dir).await.is_empty());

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
        base_uri,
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
    assert!(writer.put(vec![rejected]).await.is_err());

    let target = match &writer.mode {
        WriterMode::MemTable { state, .. } => state.read().await.memtable.target().unwrap().clone(),
        WriterMode::WalOnly { .. } => unreachable!(),
    };
    let data_dir = target
        .generation_path(&base_path, "", &shard_id)
        .join(DATA_DIR);
    assert!(blob_sidecars(store.as_ref(), &data_dir).await.is_empty());

    writer
        .put(vec![create_blob_v2_batch(
            2,
            &[BlobTestValue::Bytes(vec![8])],
        )])
        .await
        .unwrap();
    writer.close().await.unwrap();
    assert!(blob_sidecars(store.as_ref(), &data_dir).await.is_empty());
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
