// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, StructArray, UInt64Array};
use arrow_schema::{DataType, Field, Fields, Schema};
use datafusion::physical_plan::{ExecutionPlan, collect, displayable};
use datafusion::prelude::SessionContext;
use lance_core::ROW_ADDR;
use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY;
use lance_file::version::LanceFileVersion;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_index::scalar::registry::VALUE_COLUMN_NAME;
use rstest::rstest;
use uuid::Uuid;

use super::memtable::scanner::{fallback_reads, newest_checks};
use super::reconcile::Plan;
use super::scanner::{FreshTierWatermark, SsTable};
use super::util::sstable_uri;
use super::wal::WalRetryConfig;
use super::{
    DatasetMemWalExt, LsmScanner, MemTableDataTarget, ShardSnapshot, ShardWriter, WalAppender,
    arrow_schema_with_field_ids, relax_non_pk_nullability, schema_with_tombstone,
};
use crate::Dataset;
use crate::dataset::write::InsertBuilder;
use crate::dataset::{ColumnAlteration, WriteParams};
use crate::index::{CreateIndexBuilder, DatasetIndexExt};

const INDEX: &str = "code_btree";

pub(super) fn rows(input: &[(i32, bool, Option<i32>, i32)]) -> RecordBatch {
    let children = Fields::from(vec![Field::new("code", DataType::Int32, true)]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false)
            .with_metadata([(LANCE_UNENFORCED_PRIMARY_KEY.into(), "true".into())].into()),
        Field::new("attrs", DataType::Struct(children.clone()), true),
        Field::new("code", DataType::Int32, false),
    ]));
    let attrs = StructArray::new(
        children,
        vec![Arc::new(Int32Array::from_iter(
            input.iter().map(|row| row.2),
        ))],
        Some(input.iter().map(|row| row.1).collect()),
    );
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from_iter_values(input.iter().map(|row| row.0))),
            Arc::new(attrs),
            Arc::new(Int32Array::from_iter_values(input.iter().map(|row| row.3))),
        ],
    )
    .unwrap()
}

async fn write_base(uri: &str, batch: RecordBatch, version: LanceFileVersion) -> Dataset {
    let schema = batch.schema();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn create_index(dataset: &mut Dataset, column: &str, name: &str) {
    dataset
        .create_index(
            &[column],
            IndexType::BTree,
            Some(name.to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
}

async fn scan(
    scanner: LsmScanner,
    filter: &str,
    indexed: bool,
    expected: &[i32],
) -> Arc<dyn ExecutionPlan> {
    let plan = scanner
        .with_memtable_filter_indexes(indexed)
        .project(&["id"])
        .unwrap()
        .filter(filter)
        .unwrap()
        .create_plan()
        .await
        .unwrap();
    let ctx = SessionContext::new();
    let batches = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
    let mut ids: Vec<_> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, expected, "{filter}, indexes enabled: {indexed}");
    plan
}

async fn snapshot(writer: &ShardWriter) -> ShardSnapshot {
    let manifest = writer.manifest().await.unwrap().unwrap();
    ShardSnapshot {
        shard_id: writer.config().shard_id,
        spec_id: manifest.shard_spec_id,
        current_generation: manifest.current_generation,
        sstables: manifest
            .sstables
            .into_iter()
            .map(|table| SsTable {
                generation: table.generation,
                path: table.path,
            })
            .collect(),
    }
}

#[tokio::test]
async fn test_nested_btree_fresh_replay_and_flush() {
    let tmp = tempfile::tempdir().unwrap();
    let uri = format!("{}/base", tmp.path().display());
    let mut dataset = write_base(
        &uri,
        rows(&[
            (1, true, Some(7), 99),
            (2, false, Some(7), 7),
            (3, true, Some(7), 7),
        ]),
        LanceFileVersion::V2_1,
    )
    .await;

    // Historical optimize could bind the correct leaf ID while training from
    // the top-level namesake. Row 1 is missing from the posting for 7.
    let training_schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Int32, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let training = RecordBatch::try_new(
        training_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![7, 7, 99])),
            Arc::new(UInt64Array::from(vec![1, 2, 0])),
        ],
    )
    .unwrap();
    CreateIndexBuilder::new(
        &mut dataset,
        &["attrs.code"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .name(INDEX.into())
    .preprocessed_data(Box::new(RecordBatchIterator::new(
        [Ok(training)],
        training_schema,
    )))
    .await
    .unwrap();
    assert_eq!(
        dataset
            .scan()
            .filter("attrs.code = 7 AND id = 1")
            .unwrap()
            .count_rows()
            .await
            .unwrap(),
        0
    );

    dataset
        .initialize_mem_wal()
        .unsharded()
        .maintained_indexes(Vec::<String>::new())
        .execute()
        .await
        .unwrap();
    let shard = Uuid::new_v4();
    let writer = dataset.mem_wal_writer_builder(shard).open().await.unwrap();
    writer
        .put(vec![rows(&[
            (10, true, Some(7), 90),
            (11, false, Some(7), 91),
            (12, true, Some(7), 7),
        ])])
        .await
        .unwrap();
    writer.close().await.unwrap();
    dataset
        .update_mem_wal_maintained_indexes(Some(vec![INDEX.into()]))
        .await
        .unwrap();

    let writer = dataset.mem_wal_writer_builder(shard).open().await.unwrap();
    assert_eq!(writer.maintained_index_names().await, vec![INDEX]);
    let before = snapshot(&writer).await;
    assert_eq!(before.sstables.len(), 1);
    let dir_id = writer.config().dir_id.clone();
    writer
        .put(vec![rows(&[
            (10, true, Some(8), 7),
            (20, true, Some(7), 99),
            (21, false, Some(7), 99),
            (22, true, None, 7),
            (23, true, Some(7), 8),
            (24, true, Some(7), 99),
        ])])
        .await
        .unwrap();
    let pinned_refs = writer.in_memory_memtable_refs().await.unwrap();
    let watermark = FreshTierWatermark {
        active_generation: pinned_refs.active.generation,
        active_batch_count: pinned_refs.active.batch_store.len() as u64,
    };
    writer
        .put(vec![rows(&[(24, true, Some(8), 99)])])
        .await
        .unwrap();
    let pinned = LsmScanner::new(Arc::new(dataset.clone()), vec![before], vec!["id".into()])
        .with_mem_wal_dir_id(&dir_id)
        .with_in_memory_memtables(shard, pinned_refs)
        .with_fresh_tier_watermark(shard, watermark);
    scan(pinned, "attrs.code = 7", true, &[1, 3, 12, 20, 23, 24]).await;
    writer
        .delete(vec![rows(&[(3, true, None, 0)]).project(&[0]).unwrap()])
        .await
        .unwrap();
    writer
        .put(vec![rows(
            &(100..4300)
                .map(|id| (id, true, Some(8), 0))
                .collect::<Vec<_>>(),
        )])
        .await
        .unwrap();

    let mut wide = vec![1, 10, 12, 20, 23, 24];
    wide.extend(100..4300);
    let assert_in_memory = async |writer: &ShardWriter| {
        let snapshot = snapshot(writer).await;
        let refs = writer.in_memory_memtable_refs().await.unwrap();
        let scanner = || {
            LsmScanner::new(
                Arc::new(dataset.clone()),
                vec![snapshot.clone()],
                vec!["id".into()],
            )
            .with_mem_wal_dir_id(&dir_id)
            .with_in_memory_memtables(shard, refs.clone())
        };
        for indexed in [false, true] {
            let plan = scan(scanner(), "attrs.code = 7", indexed, &[1, 12, 20, 23]).await;
            assert_eq!(newest_checks(&plan) > 0, indexed);
            scan(scanner(), "attrs.code = 7 AND code = 99", indexed, &[1, 20]).await;
            scan(scanner(), "attrs.code IS NULL", indexed, &[2, 11, 21, 22]).await;
            let plan = scan(scanner(), "attrs.code >= 7", indexed, &wide).await;
            assert_eq!(fallback_reads(&plan) > 0, indexed);
        }
    };
    assert_in_memory(&writer).await;
    writer.abort().await.unwrap();
    let old_epoch = writer.epoch();
    drop(writer);

    let writer = dataset.mem_wal_writer_builder(shard).open().await.unwrap();
    assert!(writer.epoch() > old_epoch);
    assert_eq!(snapshot(&writer).await.sstables.len(), 1);
    assert_in_memory(&writer).await;
    writer.close().await.unwrap();

    let mut reopened = Dataset::open(&uri).await.unwrap();
    let writer = reopened.mem_wal_writer_builder(shard).open().await.unwrap();
    let persisted = snapshot(&writer).await;
    assert_eq!(persisted.sstables.len(), 2);
    writer.close().await.unwrap();
    let scanner = || {
        LsmScanner::new(
            Arc::new(reopened.clone()),
            vec![persisted.clone()],
            vec!["id".into()],
        )
        .with_mem_wal_dir_id(&dir_id)
    };
    let plan = scan(scanner(), "attrs.code = 7", true, &[1, 12, 20, 23]).await;
    let plan = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        plan.contains("ScalarIndexQuery") && plan.contains("CASE WHEN"),
        "{plan}"
    );
    scan(scanner(), "attrs.code = 7 AND code = 99", true, &[1, 20]).await;
    scan(scanner(), "attrs.code IS NULL", true, &[2, 11, 21, 22]).await;
    scan(scanner(), "attrs.code >= 7", true, &wide).await;

    reopened
        .alter_columns(&[ColumnAlteration::new("attrs.code".into()).rename("status".into())])
        .await
        .unwrap();
    let scanner = || {
        LsmScanner::new(
            Arc::new(reopened.clone()),
            vec![persisted.clone()],
            vec!["id".into()],
        )
        .with_mem_wal_dir_id(&dir_id)
    };
    scan(scanner(), "attrs.status = 7", true, &[1, 12, 20, 23]).await;
    scan(scanner(), "attrs.status IS NULL", true, &[2, 11, 21, 22]).await;
}

#[tokio::test]
async fn test_nested_btree_replay_reuses_unpublished_generation_after_rename() {
    let tmp = tempfile::tempdir().unwrap();
    let uri = format!("{}/base", tmp.path().display());
    let mut dataset =
        write_base(&uri, rows(&[(1, true, Some(8), 7)]), LanceFileVersion::V2_1).await;
    create_index(&mut dataset, "attrs.code", INDEX).await;
    dataset
        .initialize_mem_wal()
        .unsharded()
        .maintained_indexes(Vec::<String>::new())
        .execute()
        .await
        .unwrap();
    dataset
        .update_mem_wal_maintained_indexes(Some(vec![INDEX.into()]))
        .await
        .unwrap();

    let shard = Uuid::new_v4();
    let writer = dataset.mem_wal_writer_builder(shard).open().await.unwrap();
    let dir_id = writer.config().dir_id.clone();
    let manifest_store = writer.manifest_store();
    let before = writer.manifest().await.unwrap().unwrap();
    let epoch = writer.epoch();
    writer.abort().await.unwrap();
    drop(writer);

    // Seed the WAL and preassigned data file as they would look after the
    // former writer persisted the data and stopped before publishing it.
    let target = MemTableDataTarget::new(before.current_generation, epoch, 8);
    let appender = WalAppender::with_claimed_epoch(
        dataset.object_store(None).await.unwrap(),
        dataset.branch_location().path,
        &dir_id,
        shard,
        manifest_store.clone(),
        epoch,
        0,
        WalRetryConfig::default(),
    );
    let pk = vec!["id".to_string()];
    let stamped = arrow_schema_with_field_ids(dataset.schema());
    let storage = schema_with_tombstone(&relax_non_pk_nullability(&stamped, &pk));
    let batch = rows(&[
        (20, true, Some(7), 99),
        (21, false, Some(7), 7),
        (22, true, Some(7), 7),
    ]);
    let prepared = Plan::resolve(batch.schema().as_ref(), &storage, &pk)
        .unwrap()
        .apply(&batch)
        .unwrap();
    let appended = appender
        .append_for_target(
            vec![prepared.clone()],
            Some(&target),
            Some(target.generation),
        )
        .await
        .unwrap();
    let generation_uri = sstable_uri(&uri, &dir_id, &shard, &target.generation_dir);
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_1),
        ..Default::default()
    };
    InsertBuilder::new(generation_uri.as_str())
        .with_params(&params)
        .with_inherited_field_ids()
        .with_preassigned_data_file_name(&target.data_file_name)
        .execute_stream(RecordBatchIterator::new([Ok(prepared)], storage))
        .await
        .unwrap();
    let pending = manifest_store.refresh_latest().await.unwrap().unwrap();
    assert!(pending.sstables.is_empty());
    assert!(pending.replay_after_wal_entry_position < appended.entry_position);

    let id = dataset.schema().field("attrs.code").unwrap().id;
    dataset
        .alter_columns(&[ColumnAlteration::new("attrs.code".into()).rename("status".into())])
        .await
        .unwrap();
    assert_eq!(dataset.schema().field("attrs.status").unwrap().id, id);
    let successor = dataset.mem_wal_writer_builder(shard).open().await.unwrap();
    assert!(successor.epoch() > epoch);
    successor.close().await.unwrap();

    let published = manifest_store.refresh_latest().await.unwrap().unwrap();
    // The successor's claim appends a rowless fence after the data entry.
    assert_eq!(
        published.replay_after_wal_entry_position,
        appended.entry_position + 1
    );
    assert_eq!(published.sstables.len(), 1);
    assert_eq!(published.sstables[0].path, target.generation_dir);
    let generation = Dataset::open(&generation_uri).await.unwrap();
    assert_eq!(
        generation.fragments()[0].files[0].path,
        target.data_file_name
    );
    assert_eq!(generation.schema().field("attrs.code").unwrap().id, id);
    assert!(generation.schema().field("attrs.status").is_none());
    let indices = generation.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    assert_eq!(indices[0].name, INDEX);
    assert_eq!(indices[0].keyed_fields(), &[id]);

    let snapshot = ShardSnapshot::new(shard)
        .with_spec_id(published.shard_spec_id)
        .with_current_generation(published.current_generation)
        .with_sstable(target.generation, target.generation_dir);
    let scanner = || {
        LsmScanner::new(
            Arc::new(dataset.clone()),
            vec![snapshot.clone()],
            pk.clone(),
        )
        .with_mem_wal_dir_id(&dir_id)
    };
    scan(scanner(), "attrs.status = 7", true, &[20, 22]).await;
    scan(scanner(), "attrs.status IS NULL", true, &[21]).await;
}

#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::v2_0(LanceFileVersion::V2_0)]
#[tokio::test]
async fn test_nested_btree_unsupported_rebind_precedes_epoch_claim(
    #[case] version: LanceFileVersion,
) {
    let tmp = tempfile::tempdir().unwrap();
    let uri = format!("{}/base", tmp.path().display());
    let mut dataset = write_base(&uri, rows(&[(1, true, Some(7), 99)]), version).await;
    create_index(&mut dataset, "code", INDEX).await;
    create_index(&mut dataset, "attrs.code", "nested_candidate").await;
    dataset
        .initialize_mem_wal()
        .unsharded()
        .maintained_indexes([INDEX])
        .execute()
        .await
        .unwrap();
    assert!(
        dataset
            .update_mem_wal_maintained_indexes(Some(vec!["nested_candidate".into()]))
            .await
            .is_err()
    );

    let shard = Uuid::new_v4();
    let writer = dataset.mem_wal_writer_builder(shard).open().await.unwrap();
    let epoch = writer.epoch();
    dataset.drop_index(INDEX).await.unwrap();
    create_index(&mut dataset, "attrs.code", INDEX).await;
    let error = dataset
        .mem_wal_writer_builder(shard)
        .open()
        .await
        .err()
        .expect("older files cannot preserve Struct validity");
    assert!(error.to_string().contains("2.1"), "{error}");
    assert_eq!(
        writer
            .manifest_store()
            .refresh_latest()
            .await
            .unwrap()
            .unwrap()
            .writer_epoch,
        epoch
    );
    writer
        .put(vec![rows(&[(2, true, Some(7), 99)])])
        .await
        .unwrap();
    writer.close().await.unwrap();
}

/// Without an index on the nested field, a filter on it reads the child array
/// of each in-memory batch. A value under a null struct must stay hidden there,
/// as it does once the row is in a Lance file.
#[tokio::test]
async fn test_filter_ignores_values_under_null_struct() {
    let tmp = tempfile::tempdir().unwrap();
    let uri = format!("{}/base", tmp.path().display());
    let base = rows(&[(1, true, Some(7), 0), (2, false, Some(7), 0)]);
    let mut dataset = write_base(&uri, base, LanceFileVersion::V2_1).await;
    dataset
        .initialize_mem_wal()
        .unsharded()
        .maintained_indexes(Vec::<String>::new())
        .execute()
        .await
        .unwrap();
    let shard = Uuid::new_v4();
    let writer = dataset.mem_wal_writer_builder(shard).open().await.unwrap();
    let put = rows(&[
        (10, true, Some(7), 0),
        (11, false, Some(7), 0),
        (12, true, None, 0),
        (13, true, Some(8), 0),
    ]);
    writer.put(vec![put]).await.unwrap();

    let assert_filters = async |writer: &ShardWriter, num_sstables: usize| {
        let snapshot = snapshot(writer).await;
        assert_eq!(snapshot.sstables.len(), num_sstables);
        let refs = writer.in_memory_memtable_refs().await.unwrap();
        let scanner = || {
            LsmScanner::new(
                Arc::new(dataset.clone()),
                vec![snapshot.clone()],
                vec!["id".into()],
            )
            .with_mem_wal_dir_id(&writer.config().dir_id)
            .with_in_memory_memtables(shard, refs.clone())
        };
        scan(scanner(), "attrs.code = 7", false, &[1, 10]).await;
        scan(scanner(), "attrs.code != 7", false, &[13]).await;
        scan(scanner(), "attrs.code IS NULL", false, &[2, 11, 12]).await;
    };
    assert_filters(&writer, 0).await;

    // The rows replayed from the WAL, then the same rows in an SSTable.
    writer.abort().await.unwrap();
    drop(writer);
    let writer = dataset.mem_wal_writer_builder(shard).open().await.unwrap();
    assert_filters(&writer, 0).await;
    writer.close().await.unwrap();
    let writer = dataset.mem_wal_writer_builder(shard).open().await.unwrap();
    assert_filters(&writer, 1).await;
    writer.close().await.unwrap();
}
