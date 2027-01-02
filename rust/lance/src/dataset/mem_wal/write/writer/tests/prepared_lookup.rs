// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Point lookups that return blob columns writer-prepared.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, UInt8Type, UInt32Type, UInt64Type};
use arrow_array::{Array, RecordBatch, StructArray};
use arrow_schema::Schema as ArrowSchema;
use lance_core::datatypes::{BlobKind, BlobV2Layout};

use super::blob::lsm_read::{COLS, SHARD, k, open_ds, put};
use crate::Dataset;
use crate::dataset::mem_wal::scanner::{LsmDataSourceCollector, LsmPointLookupPlanner};
use crate::dataset::mem_wal::write::ShardWriter;
use crate::dataset::mem_wal::write::test_support::id_only_keys;
use crate::dataset::mem_wal::{DatasetMemWalExt, arrow_schema_with_field_ids};
use crate::dataset::{ColumnAlteration, NewColumnTransform};

/// A planner over the fresh tier of `ds` that returns blob columns prepared.
async fn planner(ds: &Dataset, dir: &str, writer: &ShardWriter) -> LsmPointLookupPlanner {
    let snapshots = ds.mem_wal_shard_snapshots().await.unwrap();
    let memtables = writer.in_memory_memtable_refs().await.unwrap();
    let collector = LsmDataSourceCollector::without_base_table(ds.uri().to_string(), snapshots)
        .with_mem_wal_dir_id(dir)
        .with_in_memory_memtables(SHARD, memtables);
    LsmPointLookupPlanner::new(
        collector,
        vec!["id".into()],
        Arc::new(ArrowSchema::from(ds.schema())),
    )
    .unwrap()
    .with_identity_schema(Arc::new(arrow_schema_with_field_ids(ds.schema())))
    .with_prepared_blobs()
    .unwrap()
}

/// The newest version of each of `ids` the fresh tier of `ds` holds, blob
/// columns prepared, sorted by id.
async fn lookup(
    ds: &Dataset,
    dir: &str,
    writer: &ShardWriter,
    columns: &[&str],
    ids: &[i32],
) -> RecordBatch {
    let planner = planner(ds, dir, writer).await;
    let columns: Vec<String> = columns.iter().map(|c| c.to_string()).collect();
    let keys = |ids: &[i32]| ids.iter().map(|id| vec![k(*id)]).collect::<Vec<_>>();
    let many = planner
        .lookup_many_keep_tombstone(&keys(ids), Some(&columns))
        .await
        .unwrap();
    let many = arrow_select::concat::concat_batches(&many.schema(), [&many]).unwrap();
    let many = lance_arrow::RecordBatchExt::sort_by_column(&many, 0, None).unwrap();
    // One key at a time resolves the same rows.
    let mut one = Vec::new();
    for id in ids {
        let key = keys(&[*id]);
        let found = planner.lookup_many_keep_tombstone(&key, Some(&columns));
        one.push(found.await.unwrap());
    }
    let one = arrow_select::concat::concat_batches(&many.schema(), &one).unwrap();
    assert_eq!(
        many,
        lance_arrow::RecordBatchExt::sort_by_column(&one, 0, None).unwrap()
    );
    many
}

/// The bytes of row `row` of a prepared blob column, read from where the row
/// says they are.
fn payload(ds: &Dataset, blob: &StructArray, row: usize) -> Option<Vec<u8>> {
    assert_eq!(
        BlobV2Layout::classify(blob.fields()),
        Some(BlobV2Layout::Prepared)
    );
    if blob.is_null(row) {
        return None;
    }
    let child = |name: &str| blob.column_by_name(name).unwrap().clone();
    let kind = child("kind").as_primitive::<UInt8Type>().value(row);
    if kind == BlobKind::Inline as u8 {
        return Some(child("data").as_binary::<i64>().value(row).to_vec());
    }
    assert_eq!(
        kind,
        BlobKind::ManagedWithBase as u8,
        "non-inline MemWAL prepared blob must carry ManagedWithBase kind"
    );
    assert_eq!(
        child("blob_id").as_primitive::<UInt32Type>().value(row),
        crate::dataset::mem_wal::util::MEM_WAL_BLOB_BASE_ID,
        "non-inline MemWAL prepared blob must reference MEM_WAL_BLOB_BASE_ID"
    );
    let root = ds.uri().trim_start_matches("file://");
    let uri = child("uri").as_string::<i32>().value(row).to_string();
    let at = child("position").as_primitive::<UInt64Type>().value(row) as usize;
    let len = child("blob_size").as_primitive::<UInt64Type>().value(row) as usize;
    let file = std::fs::read(format!("{root}/{uri}")).unwrap();
    Some(file[at..at + len].to_vec())
}

/// Rows 4 to 8 of `found`: key 4 deleted, then a generation's dedicated blob,
/// a memtable's inline and dedicated blobs, and a null. Each is held at the
/// top level (`blob`), in a struct and in a list.
fn assert_blobs(ds: &Dataset, found: &RecordBatch, blob: &str) {
    assert_eq!(
        found.column(0).as_primitive::<Int32Type>().values(),
        &[4, 5, 6, 7, 8]
    );
    let tombstones = found.column_by_name("_tombstone").unwrap().as_boolean();
    let want = [
        None,
        Some("sst payload"),
        Some("mem"),
        Some("mem payload"),
        None,
    ];
    let top = found.column_by_name(blob).unwrap().as_struct();
    let meta = found.column_by_name("meta").unwrap().as_struct();
    let items = found.column_by_name("blobs").unwrap().as_list::<i32>();
    for (row, want) in want.iter().enumerate() {
        assert_eq!(tombstones.value(row), row == 0);
        if row == 0 {
            continue;
        }
        let want = want.map(|s| s.as_bytes().to_vec());
        for blob in [top, meta.column(0).as_struct()] {
            assert_eq!(payload(ds, blob, row), want, "row {row}");
        }
        assert_eq!(
            payload(ds, items.value(row).as_struct(), 0),
            want,
            "row {row}"
        );
    }
}

/// A generation holding ids 4 and 5, and a memtable holding 6 to 8 and the
/// delete of 4.
async fn generation_and_memtable() -> (tempfile::TempDir, Arc<Dataset>, String, ShardWriter) {
    let (tmp, ds, dir) = open_ds(&["base"]).await;
    put(&ds, 4, &["sst", "sst payload"])
        .await
        .close()
        .await
        .unwrap();
    let writer = put(&ds, 6, &["mem", "mem payload", ""]).await;
    writer.delete(vec![id_only_keys(&[4])]).await.unwrap();
    (tmp, ds, dir, writer)
}

/// A prepared lookup returns an inline blob as bytes and a larger one as
/// the reference the WAL stored, from a memtable and from a generation.
#[tokio::test]
async fn test_point_lookup_returns_prepared_blobs() {
    let (_tmp, ds, dir, writer) = generation_and_memtable().await;
    let found = lookup(&ds, &dir, &writer, &COLS, &[1, 4, 5, 6, 7, 8]).await;
    assert_blobs(&ds, &found, "blob");
}

/// A key of another type would need a scan, which cannot return a prepared
/// blob, so the lookup is refused.
#[tokio::test]
async fn test_prepared_lookup_refuses_a_key_of_another_type() {
    let (_tmp, ds, dir, writer) = generation_and_memtable().await;
    let planner = planner(&ds, &dir, &writer).await;
    for id in [5_i64, 6] {
        let key = [vec![datafusion::common::ScalarValue::Int64(Some(id))]];
        let refused = planner
            .lookup_many_keep_tombstone(&key, None)
            .await
            .unwrap_err();
        assert!(
            matches!(refused, lance_core::Error::NotSupported { .. }),
            "expected NotSupported, got: {refused}"
        );
        assert!(
            refused.to_string().contains("primary-key index"),
            "unexpected error message: {refused}"
        );
    }
}

/// A planner that includes the base table refuses prepared-blob lookups that
/// reach the base table, since base rows are scanned rather than looked up via
/// a MemWAL primary-key index.
#[tokio::test]
async fn test_prepared_lookup_refuses_base_table_source() {
    let (_tmp, ds, dir, writer) = generation_and_memtable().await;
    let snapshots = ds.mem_wal_shard_snapshots().await.unwrap();
    let memtables = writer.in_memory_memtable_refs().await.unwrap();
    let collector = LsmDataSourceCollector::new(ds.clone(), snapshots)
        .with_mem_wal_dir_id(&dir)
        .with_in_memory_memtables(SHARD, memtables);
    let planner = LsmPointLookupPlanner::new(
        collector,
        vec!["id".into()],
        Arc::new(ArrowSchema::from(ds.schema())),
    )
    .unwrap()
    .with_identity_schema(Arc::new(arrow_schema_with_field_ids(ds.schema())))
    .with_prepared_blobs()
    .unwrap();
    let refused = planner
        .lookup_many_keep_tombstone(&[vec![k(1)]], None)
        .await
        .unwrap_err();
    assert!(
        matches!(refused, lance_core::Error::NotSupported { .. }),
        "expected NotSupported, got: {refused}"
    );
    assert!(
        refused.to_string().contains("base table"),
        "unexpected error message: {refused}"
    );

    // Single-key lookups (`lookup_keep_tombstone`) must still succeed for a
    // key held by a memtable even when the collector includes the base table,
    // and refuse only when execution falls through to the base table.
    let hit = planner
        .lookup_keep_tombstone(&[k(6)], None)
        .await
        .unwrap()
        .expect("memtable hit must not fail on lazy base arm");
    assert_eq!(
        payload(&ds, hit.column_by_name("blob").unwrap().as_struct(), 0),
        Some(b"mem".to_vec())
    );
    let miss_err = planner
        .lookup_keep_tombstone(&[k(1)], None)
        .await
        .unwrap_err();
    assert!(
        matches!(miss_err, lance_core::Error::NotSupported { .. }),
        "expected NotSupported when falling through to base table, got: {miss_err}"
    );
    assert!(
        miss_err.to_string().contains("base table"),
        "unexpected error message: {miss_err}"
    );
}

/// A memtable and a generation older than a rename and an added column are
/// read under the table's current schema, their blobs still prepared.
#[tokio::test]
async fn test_prepared_lookup_reads_a_memtable_older_than_a_schema_change() {
    let (_tmp, ds, dir, writer) = generation_and_memtable().await;
    let mut evolved = ds.as_ref().clone();
    evolved
        .alter_columns(&[ColumnAlteration::new("blob".into()).rename("clip".into())])
        .await
        .unwrap();
    let extra = vec![("extra".to_string(), "CAST(NULL AS INT)".to_string())];
    evolved
        .add_columns(NewColumnTransform::SqlExpressions(extra), None, None)
        .await
        .unwrap();

    let columns = ["id", "clip", "meta", "blobs", "extra"];
    let found = lookup(&evolved, &dir, &writer, &columns, &[1, 4, 5, 6, 7, 8, 9]).await;
    assert_blobs(&evolved, &found, "clip");
    let extra = found.column_by_name("extra").unwrap();
    assert_eq!(extra.null_count(), found.num_rows());

    // Calling `with_prepared_blobs()` before `with_identity_schema(...)` must
    // yield the exact same prepared lookup result after schema evolution.
    let snapshots = evolved.mem_wal_shard_snapshots().await.unwrap();
    let memtables = writer.in_memory_memtable_refs().await.unwrap();
    let collector =
        LsmDataSourceCollector::without_base_table(evolved.uri().to_string(), snapshots)
            .with_mem_wal_dir_id(&dir)
            .with_in_memory_memtables(SHARD, memtables);
    let reversed = LsmPointLookupPlanner::new(
        collector,
        vec!["id".into()],
        Arc::new(ArrowSchema::from(evolved.schema())),
    )
    .unwrap()
    .with_prepared_blobs()
    .unwrap()
    .with_identity_schema(Arc::new(arrow_schema_with_field_ids(evolved.schema())));
    let cols: Vec<String> = columns.iter().map(|c| c.to_string()).collect();
    let keys: Vec<_> = [1, 4, 5, 6, 7, 8, 9]
        .iter()
        .map(|id| vec![k(*id)])
        .collect();
    let found_reversed = reversed
        .lookup_many_keep_tombstone(&keys, Some(&cols))
        .await
        .unwrap();
    let found_reversed =
        lance_arrow::RecordBatchExt::sort_by_column(&found_reversed, 0, None).unwrap();
    assert_eq!(found_reversed, found);

    // A NULL key on the prepared memtable plan arm must match nothing without
    // probing the index.
    assert!(
        reversed
            .lookup_keep_tombstone(&[datafusion::common::ScalarValue::Int32(None)], Some(&cols))
            .await
            .unwrap()
            .is_none()
    );
}

/// Projecting a single Blob v2 child out of a multi-child struct succeeds
/// identically against an active memtable (both fast path and post-evolution
/// plan arm) and a flushed SSTable.
#[rstest::rstest]
#[case::active_memtable(false, false)]
#[case::active_memtable_plan_arm(false, true)]
#[case::flushed_sstable(true, false)]
#[tokio::test]
async fn test_prepared_lookup_partial_struct_projection(
    #[case] flushed: bool,
    #[case] evolve_schema: bool,
) {
    use crate::dataset::WriteParams;
    use crate::dataset::mem_wal::write::test_support::{BlobTestValue, create_blob_v2_batch};
    use arrow_array::{Int32Array, RecordBatchIterator};
    use arrow_schema::{DataType, Field};

    let make_batch = |id| {
        let base = create_blob_v2_batch(id, &[BlobTestValue::Bytes(b"hi".to_vec())]);
        let child = Arc::new(base.schema().field(1).clone().with_name("inner"));
        let sibling = Arc::new(Field::new("sibling", DataType::Int32, true));
        let meta = StructArray::new(
            vec![child, sibling].into(),
            vec![base.column(1).clone(), Arc::new(Int32Array::from(vec![42]))],
            None,
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            base.schema().field(0).clone(),
            Field::new("meta", meta.data_type().clone(), true),
        ]));
        RecordBatch::try_new(schema, vec![base.column(0).clone(), Arc::new(meta)]).unwrap()
    };

    let tmp = tempfile::tempdir().unwrap();
    let uri = format!("file://{}/base", tmp.path().display());
    let seed = make_batch(1);
    let reader = RecordBatchIterator::new([Ok(seed.clone())], seed.schema());
    let mut ds = Dataset::write(
        reader,
        &uri,
        Some(WriteParams {
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.initialize_mem_wal().unsharded().execute().await.unwrap();
    let dir = ds.mem_wal_index_details().await.unwrap().unwrap().dir_id;
    let mut writer = ds.mem_wal_writer_builder(SHARD).open().await.unwrap();
    writer.put(vec![make_batch(2)]).await.unwrap();
    if flushed {
        writer.close().await.unwrap();
        writer = ds.mem_wal_writer_builder(SHARD).open().await.unwrap();
    }
    if evolve_schema {
        ds.add_columns(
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

    let p = planner(&ds, &dir, &writer).await;
    let cols = vec!["id".to_string(), "meta.inner".to_string()];
    let row = p.lookup(&[k(2)], Some(&cols)).await.unwrap().unwrap();
    let meta = row.column_by_name("meta").unwrap().as_struct();
    assert_eq!(meta.num_columns(), 1);
    assert_eq!(
        payload(&ds, meta.column(0).as_struct(), 0),
        Some(b"hi".to_vec())
    );
    drop(p);
    writer.close().await.unwrap();
}

/// Projecting only non-blob columns in prepared mode succeeds without
/// rewriting blobs on a flushed SSTable or an active memtable.
#[tokio::test]
async fn test_prepared_lookup_non_blob_projection_on_flushed_sstable() {
    let (_tmp, ds, dir, writer) = generation_and_memtable().await;
    let p = planner(&ds, &dir, &writer).await;
    let cols = vec!["id".to_string()];
    // Key 5 lives in the flushed SSTable; key 6 lives in the active memtable.
    for id in [5, 6] {
        let row = p.lookup(&[k(id)], Some(&cols)).await.unwrap().unwrap();
        assert_eq!(row.num_columns(), 1);
        assert_eq!(
            row.column_by_name("id")
                .unwrap()
                .as_primitive::<Int32Type>()
                .value(0),
            id
        );
    }
}

/// Calling `with_identity_schema` after `with_prepared_blobs` with an invalid
/// schema must not silently swallow the schema error on subsequent lookups.
#[tokio::test]
async fn test_prepared_lookup_surfaces_bad_identity_schema_error() {
    use arrow_schema::{DataType, Field};
    use lance_arrow::ARROW_EXT_NAME_KEY;

    let (_tmp, ds, dir, writer) = generation_and_memtable().await;
    let bad_identity_schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("blob", DataType::Int32, true).with_metadata(std::collections::HashMap::from([
            (ARROW_EXT_NAME_KEY.to_string(), "lance.blob.v2".to_string()),
        ])),
    ]));

    let snapshots = ds.mem_wal_shard_snapshots().await.unwrap();
    let memtables = writer.in_memory_memtable_refs().await.unwrap();
    let collector = LsmDataSourceCollector::without_base_table(ds.uri().to_string(), snapshots)
        .with_mem_wal_dir_id(&dir)
        .with_in_memory_memtables(SHARD, memtables);
    let planner = LsmPointLookupPlanner::new(
        collector,
        vec!["id".into()],
        Arc::new(ArrowSchema::from(ds.schema())),
    )
    .unwrap()
    .with_prepared_blobs()
    .unwrap()
    .with_identity_schema(bad_identity_schema);

    let err = planner.lookup(&[k(1)], None).await.unwrap_err();
    assert!(
        matches!(
            err.find_root(),
            crate::Error::InvalidInput { .. } | crate::Error::Schema { .. }
        ),
        "expected schema/invalid-input error from bad identity schema, got {err:?}"
    );
}

/// Untyped `ScalarValue::Null` keys return no match without being rejected by
/// the stored-key type check on either active memtables or flushed SSTables.
#[tokio::test]
async fn test_prepared_lookup_handles_untyped_null_key() {
    use datafusion::common::ScalarValue;

    let (_tmp, ds, dir, writer) = generation_and_memtable().await;
    let p = planner(&ds, &dir, &writer).await;
    assert!(
        p.lookup(&[ScalarValue::Null], None)
            .await
            .unwrap()
            .is_none()
    );
    let many = p
        .lookup_many_keep_tombstone(&[vec![ScalarValue::Null], vec![k(5)]], None)
        .await
        .unwrap();
    assert_eq!(many.num_rows(), 1);
    assert_eq!(
        many.column_by_name("id")
            .unwrap()
            .as_primitive::<Int32Type>()
            .value(0),
        5
    );
}

/// `with_identity_schema` supplies field ids without overriding a subset or
/// reordered caller `base_schema` in prepared mode.
#[tokio::test]
async fn test_prepared_lookup_preserves_caller_base_schema_with_identity_schema() {
    let (_tmp, ds, dir, writer) = generation_and_memtable().await;
    let full_arrow = ArrowSchema::from(ds.schema());
    let subset_base = Arc::new(ArrowSchema::new(vec![
        full_arrow.field_with_name("blob").unwrap().clone(),
        full_arrow.field_with_name("id").unwrap().clone(),
    ]));
    let identity = Arc::new(arrow_schema_with_field_ids(ds.schema()));

    let snapshots = ds.mem_wal_shard_snapshots().await.unwrap();
    let memtables = writer.in_memory_memtable_refs().await.unwrap();
    for reversed in [false, true] {
        let collector =
            LsmDataSourceCollector::without_base_table(ds.uri().to_string(), snapshots.clone())
                .with_mem_wal_dir_id(&dir)
                .with_in_memory_memtables(SHARD, memtables.clone());
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".into()], Arc::clone(&subset_base))
                .unwrap();
        let planner = if reversed {
            planner
                .with_prepared_blobs()
                .unwrap()
                .with_identity_schema(Arc::clone(&identity))
        } else {
            planner
                .with_identity_schema(Arc::clone(&identity))
                .with_prepared_blobs()
                .unwrap()
        };

        let row = planner.lookup(&[k(6)], None).await.unwrap().unwrap();
        let names: Vec<&str> = row
            .schema_ref()
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();
        assert_eq!(names, vec!["blob", "id"]);
        assert_eq!(
            payload(&ds, row.column_by_name("blob").unwrap().as_struct(), 0),
            Some(b"mem".to_vec())
        );
    }
}

/// A prepared lookup plan built via `plan_lookup` can be executed more than once.
#[tokio::test]
async fn test_prepared_lookup_plan_is_reexecutable() {
    use datafusion::physical_plan::collect;

    let (_tmp, ds, dir, writer) = generation_and_memtable().await;
    let p = planner(&ds, &dir, &writer).await;
    let plan = p.plan_lookup(&[k(6)], None).await.unwrap();
    let ctx = datafusion::prelude::SessionContext::new().task_ctx();
    for _ in 0..2 {
        let batches = collect(Arc::clone(&plan), Arc::clone(&ctx)).await.unwrap();
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 1);
    }
}

/// An older unindexed memtable defers its refusal to execution so a single-key
/// prepared lookup that hits a newer indexed memtable still succeeds.
#[tokio::test]
async fn test_prepared_lookup_defers_older_unindexed_memtable_refusal() {
    use crate::dataset::mem_wal::index::IndexStore;
    use crate::dataset::mem_wal::scanner::InMemoryMemTableRef;

    let (_tmp, ds, dir, writer) = generation_and_memtable().await;
    let snapshots = ds.mem_wal_shard_snapshots().await.unwrap();
    let mut memtables = writer.in_memory_memtable_refs().await.unwrap();
    let newer = memtables.active.clone();
    // Place a non-empty visible unindexed memtable at an older generation
    // behind the indexed one.
    let unindexed = IndexStore::new();
    unindexed.advance_indexed_count(newer.batch_store.len());
    let older_unindexed = InMemoryMemTableRef {
        batch_store: newer.batch_store.clone(),
        index_store: Arc::new(unindexed),
        schema: newer.schema.clone(),
        generation: newer.generation.saturating_sub(1),
    };
    memtables.frozen.push(older_unindexed);

    let collector = LsmDataSourceCollector::without_base_table(ds.uri().to_string(), snapshots)
        .with_mem_wal_dir_id(&dir)
        .with_in_memory_memtables(SHARD, memtables);
    let planner = LsmPointLookupPlanner::new(
        collector,
        vec!["id".into()],
        Arc::new(ArrowSchema::from(ds.schema())),
    )
    .unwrap()
    .with_identity_schema(Arc::new(arrow_schema_with_field_ids(ds.schema())))
    .with_prepared_blobs()
    .unwrap();

    // Key 6 hits the newer indexed memtable without polling the older unindexed arm.
    let hit = planner
        .lookup_keep_tombstone(&[k(6)], None)
        .await
        .unwrap()
        .expect("newer indexed memtable hit must succeed");
    assert_eq!(
        payload(&ds, hit.column_by_name("blob").unwrap().as_struct(), 0),
        Some(b"mem".to_vec())
    );

    // A missing key falls through to the older unindexed memtable and refuses.
    let err = planner
        .lookup_keep_tombstone(&[k(999)], None)
        .await
        .unwrap_err();
    assert!(
        matches!(err, lance_core::Error::NotSupported { .. }),
        "expected NotSupported when polling older unindexed memtable, got: {err}"
    );
}

/// An empty memtable with no primary-key index misses cleanly instead of
/// refusing, allowing prepared lookups to resolve from older generations.
#[tokio::test]
async fn test_prepared_lookup_skips_empty_unindexed_newest_memtable() {
    use crate::dataset::mem_wal::index::IndexStore;
    use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
    use crate::dataset::mem_wal::scanner::InMemoryMemTableRef;

    let (_tmp, ds, dir, writer) = generation_and_memtable().await;
    let snapshots = ds.mem_wal_shard_snapshots().await.unwrap();
    let mut memtables = writer.in_memory_memtable_refs().await.unwrap();
    let active_gen = memtables.active.generation;
    let empty_newest = InMemoryMemTableRef {
        batch_store: Arc::new(BatchStore::with_capacity(4)),
        index_store: Arc::new(IndexStore::new()),
        schema: memtables.active.schema.clone(),
        generation: active_gen + 1,
    };
    let old_active = std::mem::replace(&mut memtables.active, empty_newest);
    memtables.frozen.push(old_active);

    let collector = LsmDataSourceCollector::without_base_table(ds.uri().to_string(), snapshots)
        .with_mem_wal_dir_id(&dir)
        .with_in_memory_memtables(SHARD, memtables);
    let planner = LsmPointLookupPlanner::new(
        collector,
        vec!["id".into()],
        Arc::new(ArrowSchema::from(ds.schema())),
    )
    .unwrap()
    .with_identity_schema(Arc::new(arrow_schema_with_field_ids(ds.schema())))
    .with_prepared_blobs()
    .unwrap();

    // Key 5 (flushed SSTable) and key 6 (older indexed memtable) both resolve
    // cleanly through `lookup_keep_tombstone` and `lookup` despite the empty
    // unindexed newest memtable in front.
    let from_sst = planner
        .lookup_keep_tombstone(&[k(5)], None)
        .await
        .unwrap()
        .expect("SSTable hit behind empty unindexed memtable must succeed");
    assert_eq!(
        payload(&ds, from_sst.column_by_name("blob").unwrap().as_struct(), 0),
        Some(b"sst payload".to_vec())
    );
    let from_mem = planner
        .lookup(&[k(6)], None)
        .await
        .unwrap()
        .expect("older memtable hit behind empty unindexed memtable must succeed");
    assert_eq!(
        payload(&ds, from_mem.column_by_name("blob").unwrap().as_struct(), 0),
        Some(b"mem".to_vec())
    );
}
