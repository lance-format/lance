// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::mem_wal::DatasetMemWalExt;
use crate::dataset::mem_wal::scanner::{LsmScanner, ShardSnapshot};
use crate::dataset::mem_wal::test_util::{FailControls, observable_store_params};
use crate::dataset::mem_wal::util::sstable_uri;
use crate::dataset::mem_wal::{TOMBSTONE, arrow_schema_with_field_ids};
use crate::dataset::{ColumnAlteration, InsertBuilder, NewColumnTransform, WriteParams};
use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{
    ArrayRef, BooleanArray, RecordBatchIterator, StringArray, StructArray, UInt64Array,
};
use arrow_schema::{DataType, Field};
use lance_core::datatypes::BLOB_V2_LOGICAL_FIELDS;
use lance_index::mem_wal::ShardManifest;
use lance_io::object_store::ObjectStoreRegistry;

mod nested_btree;
mod stale_owner;

#[rstest]
#[case::data_file_only(false)]
#[case::inner_manifest(true)]
#[tokio::test]
async fn test_complete_blob_layout_recovers_reserved_generation(#[case] has_manifest: bool) {
    let complete_blob = |start_id, values: &[BlobTestValue]| {
        let batch = create_blob_v2_batch(start_id, values);
        let schema = batch.schema();
        let index = schema.index_of("blob").unwrap();
        let blob = batch.column(index).as_struct();
        let mut children = blob.columns().to_vec();
        children
            .extend((0..2).map(|_| Arc::new(UInt64Array::new_null(batch.num_rows())) as ArrayRef));
        let data_type = DataType::Struct(BLOB_V2_LOGICAL_FIELDS.clone());
        let mut fields = schema.fields().to_vec();
        fields[index] = Arc::new(fields[index].as_ref().clone().with_data_type(data_type));
        let mut columns = batch.columns().to_vec();
        columns[index] = Arc::new(
            StructArray::try_new(
                BLOB_V2_LOGICAL_FIELDS.clone(),
                children,
                blob.nulls().cloned(),
            )
            .unwrap(),
        );
        RecordBatch::try_new(
            Arc::new(ArrowSchema::new_with_metadata(
                fields,
                schema.metadata().clone(),
            )),
            columns,
        )
        .unwrap()
    };

    let mut fixture =
        Fixture::new(complete_blob(90, &[BlobTestValue::Bytes(b"base".to_vec())])).await;
    fixture
        .dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    fixture.dataset = DatasetBuilder::from_uri(&fixture.uri)
        .with_store_params(fixture.config.store_params.clone().unwrap())
        .load()
        .await
        .unwrap();
    assert_eq!(
        fixture
            .dataset
            .schema()
            .field("blob")
            .unwrap()
            .children
            .len(),
        4
    );

    let writer = fixture.open_indexed(&fixture.dataset).await;
    fixture.config.dir_id = writer.config().dir_id.clone();
    writer
        .put(vec![complete_blob(
            1,
            &[
                BlobTestValue::Bytes(b"packed".to_vec()),
                BlobTestValue::Bytes(b"second".to_vec()),
            ],
        )])
        .await
        .unwrap();
    let target = fixture.target(1).await;
    fixture.fail_close(writer, has_manifest).await;

    let uri = fixture.generation_uri(&target.generation_dir);
    let file = fixture
        .data_dir(&target)
        .join(target.data_file_name.as_str());
    let bytes = fixture.store.read_one_all(&file).await.unwrap();
    let inner = Dataset::open(&uri).await;
    if has_manifest {
        assert_eq!(
            inner
                .unwrap()
                .schema()
                .field("blob")
                .unwrap()
                .children
                .len(),
            2
        );
    } else {
        assert!(matches!(inner, Err(Error::DatasetNotFound { .. })));
    }
    let before = fixture.manifest().await;
    assert!(before.sstables.is_empty());
    assert_eq!(before.replay_after_wal_entry_position, 0);

    fixture
        .open_indexed(&fixture.dataset)
        .await
        .close()
        .await
        .unwrap();
    let after = fixture.manifest().await;
    assert_eq!(after.sstables.len(), 1);
    assert_eq!(after.sstables[0].path, target.generation_dir);
    assert!(after.replay_after_wal_entry_position >= 1);
    assert_eq!(fixture.store.read_one_all(&file).await.unwrap(), bytes);
    let generation = Arc::new(Dataset::open(&uri).await.unwrap());
    let blobs = generation
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    for (blob, expected) in blobs.iter().zip([b"packed", b"second"]) {
        assert_eq!(
            blob.as_ref().unwrap().read().await.unwrap().as_ref(),
            expected
        );
    }
}

struct Fixture {
    _temp: tempfile::TempDir,
    uri: String,
    base: Path,
    store: Arc<ObjectStore>,
    dataset: Dataset,
    config: ShardWriterConfig,
    controls: Arc<FailControls>,
}

impl Fixture {
    async fn new(batch: RecordBatch) -> Self {
        let (_, _, uri, temp) = create_local_store().await;
        let (params, controls) = observable_store_params();
        let (store, base) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            &uri,
            &params,
        )
        .await
        .unwrap();
        let schema = batch.schema();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)].into_iter(), schema),
            &uri,
            None,
        )
        .await
        .unwrap();
        Self {
            _temp: temp,
            uri,
            base,
            store,
            dataset,
            config: ShardWriterConfig {
                shard_id: Uuid::new_v4(),
                durable_write: true,
                max_wal_buffer_size: 1,
                max_wal_flush_interval: Some(Duration::from_millis(10)),
                store_params: Some(params),
                ..Default::default()
            },
            controls,
        }
    }

    async fn open_indexed(&self, base: &Dataset) -> ShardWriter {
        let mut builder = base
            .mem_wal_writer_builder(self.config.shard_id)
            .with_durable_write(self.config.durable_write)
            .with_max_wal_buffer_size(self.config.max_wal_buffer_size)
            .with_max_wal_flush_interval(self.config.max_wal_flush_interval.unwrap());
        if let Some(warmer) = &self.config.warmer {
            builder = builder.with_warmer(warmer.clone());
        }
        builder.open().await.unwrap()
    }

    async fn open(&self, base: &Dataset) -> ShardWriter {
        self.open_on_shard(base, self.config.shard_id).await
    }

    async fn open_on_shard(&self, base: &Dataset, shard_id: Uuid) -> ShardWriter {
        ShardWriter::open(
            self.store.clone(),
            self.base.clone(),
            self.uri.clone(),
            ShardWriterConfig {
                shard_id,
                ..self.config.clone()
            },
            Arc::new(arrow_schema_with_field_ids(base.schema())),
            vec![],
        )
        .await
        .unwrap()
    }

    async fn fail_close(&self, writer: ShardWriter, has_manifest: bool) {
        self.controls.fail_writes_under(if has_manifest {
            "_gen_1/bloom_filter.bin"
        } else {
            "_gen_1/_versions/"
        });
        assert!(writer.close().await.is_err());
        self.controls.clear_write_failures();
    }

    async fn target(&self, position: u64) -> MemTableDataTarget {
        WalTailer::new(
            self.store.clone(),
            self.base.clone(),
            &self.config.dir_id,
            self.config.shard_id,
        )
        .read_entry(position)
        .await
        .unwrap()
        .unwrap()
        .target
        .unwrap()
    }

    fn data_dir(&self, target: &MemTableDataTarget) -> Path {
        target
            .generation_path(&self.base, &self.config.dir_id, &self.config.shard_id)
            .join(DATA_DIR)
    }

    fn generation_uri(&self, name: &str) -> String {
        sstable_uri(&self.uri, &self.config.dir_id, &self.config.shard_id, name)
    }

    async fn manifest(&self) -> ShardManifest {
        ShardManifestStore::new(
            self.store.clone(),
            &self.base,
            &self.config.dir_id,
            self.config.shard_id,
            1,
        )
        .refresh_latest()
        .await
        .unwrap()
        .unwrap()
    }

    // Model the file a legacy owner can materialize after projecting WAL to a
    // stale snapshot. Leave the shard publication for the normal writer path.
    async fn stage_legacy_generation(
        &self,
        writer: &ShardWriter,
        target: &MemTableDataTarget,
        has_manifest: bool,
    ) {
        let WriterMode::MemTable { state, .. } = &writer.mode else {
            panic!("test requires a memtable writer");
        };
        let state = state.read().await;
        let batches = state.memtable.scan_batches().await.unwrap();
        let schema = state.memtable.schema().clone();
        let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
        let params = WriteParams {
            data_storage_version: Some(
                self.dataset
                    .manifest()
                    .data_storage_format
                    .lance_file_format()
                    .to_selector(),
            ),
            store_params: self.config.store_params.clone(),
            ..Default::default()
        };
        if !has_manifest {
            self.controls.fail_writes_under("_gen_1/_versions/");
        }
        let result = InsertBuilder::new(self.generation_uri(&target.generation_dir).as_str())
            .with_params(&params)
            .with_inherited_field_ids()
            .with_dictionary_split_disabled()
            .with_preassigned_data_file_name(&target.data_file_name)
            .execute_stream(reader)
            .await;
        self.controls.clear_write_failures();
        assert_eq!(result.is_ok(), has_manifest, "{result:?}");
    }
}

fn blob_row(id: i32, blob: &[u8]) -> RecordBatch {
    create_blob_v2_batch(id, &[BlobTestValue::Bytes(blob.to_vec())])
}

fn with_column(batch: RecordBatch, name: &str, column: arrow_array::ArrayRef) -> RecordBatch {
    let mut fields = batch.schema().fields().to_vec();
    fields.push(Arc::new(Field::new(name, column.data_type().clone(), true)));
    let mut columns = batch.columns().to_vec();
    columns.push(column);
    RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns).unwrap()
}

fn with_note(id: i32, blob: &[u8], name: &str, value: &str) -> RecordBatch {
    with_column(
        blob_row(id, blob),
        name,
        Arc::new(StringArray::from(vec![value])),
    )
}

#[derive(Clone, Copy)]
enum SchemaChange {
    Rename,
    RenameBack,
    Drop,
}

#[rstest]
#[case::rename(SchemaChange::Rename)]
#[case::rename_back(SchemaChange::RenameBack)]
#[case::drop_column(SchemaChange::Drop)]
#[tokio::test]
async fn test_reserved_file_recovers_historical_schema(#[case] change: SchemaChange) {
    let mut fixture = Fixture::new(with_note(90, b"base", "note", "base")).await;
    let writer = fixture.open(&fixture.dataset).await;
    writer
        .put(vec![with_note(1, b"packed", "note", "durable")])
        .await
        .unwrap();
    let target = fixture.target(1).await;
    let physical_name = if matches!(change, SchemaChange::RenameBack) {
        // A successor can materialize already-durable rows in a new schema
        // without appending any entry that records that schema.
        drop(writer);
        fixture
            .dataset
            .alter_columns(&[ColumnAlteration::new("note".into()).rename("body".into())])
            .await
            .unwrap();
        fixture
            .fail_close(fixture.open(&fixture.dataset).await, false)
            .await;
        fixture
            .dataset
            .alter_columns(&[ColumnAlteration::new("body".into()).rename("note".into())])
            .await
            .unwrap();
        "body"
    } else {
        fixture.fail_close(writer, false).await;
        match change {
            SchemaChange::Rename => fixture
                .dataset
                .alter_columns(&[ColumnAlteration::new("note".into()).rename("body".into())])
                .await
                .unwrap(),
            SchemaChange::Drop => fixture.dataset.drop_columns(&["note"]).await.unwrap(),
            SchemaChange::RenameBack => unreachable!(),
        }
        "note"
    };
    let current_name = match change {
        SchemaChange::Rename => Some("body"),
        SchemaChange::RenameBack => Some("note"),
        SchemaChange::Drop => None,
    };
    let reserved = fixture
        .data_dir(&target)
        .join(target.data_file_name.as_str());
    let before = fixture.store.read_one_all(&reserved).await.unwrap();
    assert!(fixture.manifest().await.sstables.is_empty());
    let latest = fixture.open(&fixture.dataset).await;
    let new_row = match current_name {
        Some(name) => with_note(2, b"successor", name, "fresh"),
        None => blob_row(2, b"successor"),
    };
    latest.put(vec![new_row]).await.unwrap();
    latest.close().await.unwrap();

    let manifest = fixture.manifest().await;
    assert_eq!(manifest.sstables.len(), 2);
    assert_eq!(manifest.current_generation, 3);
    assert_eq!(manifest.sstables[0].path, target.generation_dir);
    assert!(manifest.replay_after_wal_entry_position >= 3);
    assert_eq!(fixture.store.read_one_all(&reserved).await.unwrap(), before);
    for (position, (sstable, expected)) in manifest
        .sstables
        .iter()
        .zip([b"packed".as_slice(), b"successor"])
        .enumerate()
    {
        let dataset = Arc::new(
            Dataset::open(&fixture.generation_uri(&sstable.path))
                .await
                .unwrap(),
        );
        let blobs = dataset.take_blobs_by_indices(&[0], "blob").await.unwrap();
        assert_eq!(
            blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            expected
        );
        if position == 0 {
            let mut scan = dataset.scan();
            scan.project(&[physical_name]).unwrap();
            let rows = scan.try_into_batch().await.unwrap();
            assert_eq!(rows[physical_name].as_string::<i32>().value(0), "durable");
        }
    }
    let snapshot = manifest.sstables.iter().fold(
        ShardSnapshot::new(fixture.config.shard_id)
            .with_current_generation(manifest.current_generation),
        |snapshot, sstable| snapshot.with_sstable(sstable.generation, sstable.path.clone()),
    );
    let latest_schema: ArrowSchema = fixture.dataset.schema().into();
    let batches = LsmScanner::without_base_table(
        Arc::new(latest_schema),
        &fixture.uri,
        vec![snapshot],
        vec!["id".to_string()],
    )
    .with_identity_schema(Arc::new(arrow_schema_with_field_ids(
        fixture.dataset.schema(),
    )))
    .try_into_batch()
    .await
    .unwrap();
    let ids = batches["id"].as_primitive::<Int32Type>();
    assert_eq!(ids.len(), 2);
    if let Some(name) = current_name {
        let values = batches[name].as_string::<i32>();
        for row in 0..2 {
            assert_eq!(
                values.value(row),
                if ids.value(row) == 1 {
                    "durable"
                } else {
                    "fresh"
                }
            );
        }
    } else {
        assert!(batches.column_by_name("note").is_none());
    }
    let reopened = fixture.open(&fixture.dataset).await;
    assert_eq!(reopened.memtable_stats().await.unwrap().row_count, 0);
    reopened.close().await.unwrap();
}

#[rstest]
#[case::data_only(false, false)]
#[case::inner_manifest(true, false)]
#[case::inner_manifest_local_id_collision(true, true)]
#[tokio::test]
async fn test_replay_refuses_reserved_file_missing_durable_field(
    #[case] has_manifest: bool,
    #[case] collision: bool,
) {
    let mut fixture = Fixture::new(blob_row(90, b"base")).await;
    let stale = fixture.dataset.clone();
    let (name, data_type, value): (_, _, arrow_array::ArrayRef) = if collision {
        (
            "flag",
            DataType::Boolean,
            Arc::new(BooleanArray::from(vec![false])),
        )
    } else {
        (
            "note",
            DataType::Utf8,
            Arc::new(StringArray::from(vec!["keep"])),
        )
    };
    let mut added = Vec::new();
    let mut batch = blob_row(1, b"packed");
    if collision {
        // A Blob's physical schema may allocate extra child IDs. Discover the
        // generation-local ID from an actual flush using the stale schema.
        let probe_shard = Uuid::new_v4();
        let probe = fixture.open_on_shard(&stale, probe_shard).await;
        probe.put(vec![blob_row(80, b"probe")]).await.unwrap();
        probe.close().await.unwrap();
        let manifest =
            ShardManifestStore::new(fixture.store.clone(), &fixture.base, "", probe_shard, 1)
                .refresh_latest()
                .await
                .unwrap()
                .unwrap();
        let generation = Dataset::open(&format!(
            "{}/_mem_wal/{}/{}",
            fixture.uri, probe_shard, manifest.sstables[0].path
        ))
        .await
        .unwrap();
        let tombstone_id = generation.schema().field(TOMBSTONE).unwrap().id;
        for id in stale.manifest().max_field_id() + 1..tombstone_id {
            let pad = format!("pad_{id}");
            added.push(Field::new(&pad, DataType::Int32, true));
            batch = with_column(
                batch,
                &pad,
                arrow_array::new_null_array(&DataType::Int32, 1),
            );
        }
    }
    added.push(Field::new(name, data_type, true));
    fixture
        .dataset
        .add_columns(
            NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(added))),
            None,
            None,
        )
        .await
        .unwrap();
    let first = fixture.open(&fixture.dataset).await;
    first
        .put(vec![with_column(batch, name, value)])
        .await
        .unwrap();
    let wal_path = first.wal_flusher.wal_appender().wal_entry_path(1);
    let wal_before = fixture.store.read_one_all(&wal_path).await.unwrap();
    let target = fixture.target(1).await;
    drop(first);
    let stale_owner = fixture.open(&stale).await;
    fixture
        .stage_legacy_generation(&stale_owner, &target, has_manifest)
        .await;
    drop(stale_owner);
    if collision {
        let generation = Dataset::open(&fixture.generation_uri(&target.generation_dir))
            .await
            .unwrap();
        assert_eq!(
            generation.schema().field(TOMBSTONE).unwrap().id,
            fixture.dataset.schema().field(name).unwrap().id,
        );
    }
    let data_dir = fixture.data_dir(&target);
    let file = data_dir.clone().join(target.data_file_name.as_str());
    let file_before = fixture.store.read_one_all(&file).await.unwrap();
    let sidecars = blob_sidecars(&fixture.store, &data_dir).await;
    assert_eq!(sidecars.len(), 1);
    let sidecar_before = fixture.store.read_one_all(&sidecars[0]).await.unwrap();
    let before = fixture.manifest().await;
    let recovered = fixture.open(&fixture.dataset).await;
    let error = recovered.close().await.unwrap_err();
    assert!(
        error.to_string().contains("would lose replayed row values"),
        "{error}"
    );
    let after = fixture.manifest().await;
    assert_eq!(before.current_generation, after.current_generation);
    assert_eq!(
        before.replay_after_wal_entry_position,
        after.replay_after_wal_entry_position
    );
    assert!(after.sstables.is_empty());
    assert_eq!(
        fixture.store.read_one_all(&file).await.unwrap(),
        file_before
    );
    assert_eq!(
        fixture.store.read_one_all(&wal_path).await.unwrap(),
        wal_before
    );
    assert_eq!(blob_sidecars(&fixture.store, &data_dir).await, sidecars);
    assert_eq!(
        fixture.store.read_one_all(&sidecars[0]).await.unwrap(),
        sidecar_before
    );
}
