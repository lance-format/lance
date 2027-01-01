// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Point lookups that return blob columns writer-prepared.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, UInt8Type, UInt64Type};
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
    if child("kind").as_primitive::<UInt8Type>().value(row) == BlobKind::Inline as u8 {
        return Some(child("data").as_binary::<i64>().value(row).to_vec());
    }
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
}
