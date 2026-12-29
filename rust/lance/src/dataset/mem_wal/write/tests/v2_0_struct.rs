// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lance v2.0 struct tombstone flush repair and null-struct `put()` tests.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int8Type, Int32Type};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, FixedSizeListArray, Float32Array, Int8Array, Int32Array,
    Int64Array, ListArray, RecordBatch, RecordBatchIterator, StringArray, StructArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema};
use lance_core::Error;
use lance_encoding::constants::PACKED_STRUCT_META_KEY;
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_io::storage::Storage;
use rstest::rstest;
use tempfile::TempDir;
use uuid::Uuid;

use super::super::ShardWriter;
use super::super::test_support::{create_pk_test_schema, id_only_keys};
use crate::Dataset;
use crate::dataset::WriteParams;
use crate::dataset::mem_wal::{
    DatasetMemWalExt, LsmScanner, manifest::ShardManifestStore, util::sstable_uri, wal::WalTailer,
};
use crate::dataset::scanner::ColumnOrdering;

async fn write_table(
    base: RecordBatch,
    ver: LanceFileVersion,
) -> (Arc<Dataset>, String, String, TempDir) {
    let tmp = tempfile::tempdir().unwrap();
    let uri = format!("file://{}", tmp.path().display());
    let params = WriteParams::with_storage_version(ver);
    let schema = base.schema();
    let reader = RecordBatchIterator::new([Ok(base)], schema);
    let mut ds = Dataset::write(reader, &uri, Some(params)).await.unwrap();
    ds.initialize_mem_wal().execute().await.unwrap();
    let dir_id = ds.mem_wal_index_details().await.unwrap().unwrap().dir_id;
    (Arc::new(ds), uri, dir_id, tmp)
}

async fn open_writer(ds: &Dataset, shard: Uuid, memtable: bool) -> ShardWriter {
    ds.mem_wal_writer_builder(shard)
        .with_enable_memtable(memtable)
        .with_durable_write(true)
        .with_max_wal_buffer_size(1)
        .open()
        .await
        .unwrap()
}

async fn scan_by_id(ds: Arc<Dataset>, filter: Option<&str>) -> RecordBatch {
    let mut s = LsmScanner::latest(ds).await.unwrap();
    if let Some(f) = filter {
        s = s.filter(f).unwrap();
    }
    let ord = vec![ColumnOrdering::asc_nulls_first("id".into())];
    let s = s.order_by(Some(ord)).unwrap();
    s.try_into_batch().await.unwrap()
}

fn ids(batch: &RecordBatch) -> &[i32] {
    batch["id"].as_primitive::<Int32Type>().values()
}

async fn assert_sstables_v2_0(uri: &str, dir_id: &str, shard: Uuid, count: usize) {
    let (store, path) = Storage::from_uri(uri).await.unwrap();
    let store = ShardManifestStore::new(store, &path, dir_id, shard, 2);
    let m = store.latest().await.unwrap().unwrap();
    assert_eq!(m.sstables.len(), count);
    for sst in &m.sstables {
        let gen_uri = sstable_uri(uri, dir_id, &shard, &sst.path);
        let ds = Dataset::open(&gen_uri).await.unwrap();
        let ver = ds.manifest().data_storage_format.lance_file_format();
        assert_eq!(ver, ConcreteFileVersion::V2_0);
    }
}

async fn assert_wal_empty(uri: &str, dir_id: &str, shard: Uuid) {
    let (store, path) = Storage::from_uri(uri).await.unwrap();
    let tail = WalTailer::new(store, path, dir_id, shard);
    assert!(tail.read_entry(1).await.unwrap().is_none());
}

fn assert_v2_0_err(err: Error, field: &str) {
    assert!(matches!(err, Error::InvalidInput { .. }));
    let msg = err.to_string();
    let ok = msg.contains(field) && msg.contains("file version 2.1 or later");
    assert!(ok, "{msg}");
}

fn make_struct(cols: &[(&str, bool, ArrayRef)]) -> ArrayRef {
    let fs: Fields = cols
        .iter()
        .map(|(n, null, a)| Field::new(*n, a.data_type().clone(), *null))
        .collect();
    let arrs = cols.iter().map(|(_, _, a)| a.clone()).collect();
    Arc::new(StructArray::new(fs, arrs, None))
}

fn all_shapes_batch(row_ids: &[i32]) -> RecordBatch {
    let i64s: ArrayRef = Arc::new(Int64Array::from_iter_values(
        row_ids.iter().map(|&i| i64::from(i) * 10),
    ));
    let opt_vals = row_ids
        .iter()
        .map(|&i| (i != 2).then_some(i64::from(i) * 10));
    let opt_a: ArrayRef = Arc::new(Int64Array::from_iter(opt_vals));
    let strs = |p: &str| StringArray::from_iter_values(row_ids.iter().map(|i| format!("{p}{i}")));
    let d_keys = Int8Array::from_iter_values(0..row_ids.len() as i8);
    let dict: ArrayRef = Arc::new(DictionaryArray::new(d_keys, Arc::new(strs("d"))));
    let f32s: ArrayRef = Arc::new(Float32Array::from_iter_values(
        row_ids.iter().map(|&i| i as f32 + 0.5),
    ));
    let fsl_v = Arc::new(Float32Array::from_iter_values(
        row_ids.iter().flat_map(|&i| [i as f32, i as f32 + 1.0]),
    ));
    let fsl_f = Arc::new(Field::new("item", DataType::Float32, true));
    let fsl =
        FixedSizeListArray::try_new_with_length(fsl_f, 2, fsl_v, None, row_ids.len()).unwrap();

    let opt = make_struct(&[("a", true, opt_a)]);
    let nested = make_struct(&[("inner", true, make_struct(&[("a", false, i64s.clone())]))]);
    let strict = make_struct(&[
        ("a", false, i64s.clone()),
        ("label", false, Arc::new(strs("s"))),
        ("tag", false, dict),
    ]);
    let packed = make_struct(&[("a", true, i64s), ("b", false, f32s)]);
    let with_fsl = make_struct(&[("vec", false, Arc::new(fsl))]);
    let meta = HashMap::from([(PACKED_STRUCT_META_KEY.to_string(), "true".to_string())]);
    let schema = Arc::new(ArrowSchema::new(vec![
        create_pk_test_schema().field(0).clone(),
        Field::new("opt", opt.data_type().clone(), true),
        Field::new("nested", nested.data_type().clone(), true),
        Field::new("strict", strict.data_type().clone(), false),
        Field::new("packed", packed.data_type().clone(), true).with_metadata(meta),
        Field::new("with_fsl", with_fsl.data_type().clone(), true),
    ]));
    let id_col: ArrayRef = Arc::new(Int32Array::from(row_ids.to_vec()));
    RecordBatch::try_new(schema, vec![id_col, opt, nested, strict, packed, with_fsl]).unwrap()
}

#[tokio::test]
async fn test_v2_0_delete_flush_reopen_and_scan_all_struct_shapes() {
    let base = all_shapes_batch(&[1, 2]);
    let (ds, uri, dir_id, _tmp) = write_table(base, LanceFileVersion::V2_0).await;
    let shard = Uuid::new_v4();

    let w = open_writer(&ds, shard, true).await;
    w.put(vec![all_shapes_batch(&[3])]).await.unwrap();
    w.delete(vec![id_only_keys(&[1])]).await.unwrap();
    w.close().await.unwrap();

    let w2 = open_writer(&ds, shard, true).await;
    w2.put(vec![all_shapes_batch(&[4])]).await.unwrap();
    w2.delete(vec![id_only_keys(&[3])]).await.unwrap();
    w2.close().await.unwrap();

    assert_sstables_v2_0(&uri, &dir_id, shard, 2).await;

    let got = scan_by_id(ds.clone(), None).await;
    let exp = all_shapes_batch(&[2, 4]);
    for name in ["id", "opt", "nested", "packed", "with_fsl"] {
        assert_eq!(got[name].as_ref(), exp[name].as_ref(), "column {name}");
    }
    let (s_got, s_exp) = (got["strict"].as_struct(), exp["strict"].as_struct());
    assert_eq!(s_got.column(0).as_ref(), s_exp.column(0).as_ref());
    assert_eq!(s_got.column(1).as_ref(), s_exp.column(1).as_ref());
    let dict = s_got.column(2).as_dictionary::<Int8Type>();
    let tags = dict.downcast_dict::<StringArray>().unwrap();
    assert_eq!(
        tags.into_iter().collect::<Vec<_>>(),
        vec![Some("d2"), Some("d4")]
    );

    assert_eq!(ids(&scan_by_id(ds, Some("id < 3")).await), &[2]);
}

#[tokio::test]
async fn test_v2_0_reopen_replays_tombstone_from_wal_and_flushes() {
    let base = all_shapes_batch(&[1, 2]);
    let (ds, uri, dir_id, _tmp) = write_table(base, LanceFileVersion::V2_0).await;
    let shard = Uuid::new_v4();

    let w = open_writer(&ds, shard, true).await;
    w.put(vec![all_shapes_batch(&[3])]).await.unwrap();
    w.delete(vec![id_only_keys(&[1])]).await.unwrap();
    drop(w);

    assert_sstables_v2_0(&uri, &dir_id, shard, 0).await;
    open_writer(&ds, shard, true).await.close().await.unwrap();
    assert_sstables_v2_0(&uri, &dir_id, shard, 1).await;
    assert_eq!(ids(&scan_by_id(ds, None).await), &[2, 3]);
}

fn struct_a(val: Option<i64>) -> ArrayRef {
    let fs = Fields::from(vec![Field::new("a", DataType::Int64, true)]);
    match val {
        Some(v) => Arc::new(StructArray::new(
            fs,
            vec![Arc::new(Int64Array::from(vec![v]))],
            None,
        )),
        None => Arc::new(StructArray::new_null(fs, 1)),
    }
}

fn rows(col_name: &str, make: fn(Option<i64>) -> ArrayRef) -> [RecordBatch; 3] {
    let pk = create_pk_test_schema().field(0).clone();
    [(1, Some(10)), (2, None), (3, Some(30))].map(|(id, v)| {
        let col = make(v);
        let f = Field::new(col_name, col.data_type().clone(), true);
        let schema = Arc::new(ArrowSchema::new(vec![pk.clone(), f]));
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![id])), col]).unwrap()
    })
}

fn nested(v: Option<i64>) -> ArrayRef {
    make_struct(&[("inner", true, struct_a(v))])
}

fn list_item(v: Option<i64>) -> ArrayRef {
    let vals = struct_a(v);
    let item = Arc::new(Field::new("item", vals.data_type().clone(), true));
    let off = OffsetBuffer::from_lengths([1]);
    Arc::new(ListArray::new(item, off, vals, None))
}

#[rstest]
#[case::top_level(rows("meta", struct_a), "meta")]
#[case::nested(rows("meta", nested), "inner")]
#[case::list_item(rows("items", list_item), "item")]
#[tokio::test]
async fn test_v2_0_put_rejects_null_struct(#[case] batches: [RecordBatch; 3], #[case] field: &str) {
    let [base, bad, good] = batches;
    let (ds, uri, dir_id, _tmp) = write_table(base, LanceFileVersion::V2_0).await;
    let shard = Uuid::new_v4();
    let w = open_writer(&ds, shard, true).await;

    assert_v2_0_err(w.put(vec![bad]).await.unwrap_err(), field);
    assert_wal_empty(&uri, &dir_id, shard).await;

    w.put(vec![good]).await.unwrap();
    w.close().await.unwrap();
    assert_eq!(ids(&scan_by_id(ds, None).await), &[1, 3]);
}

#[tokio::test]
async fn test_v2_0_wal_only_put_rejects_null_struct() {
    let [base, bad, _] = rows("meta", struct_a);
    let (ds, uri, dir_id, _tmp) = write_table(base, LanceFileVersion::V2_0).await;
    let shard = Uuid::new_v4();
    let w = open_writer(&ds, shard, false).await;

    assert_v2_0_err(w.put(vec![bad]).await.unwrap_err(), "meta");
    w.close().await.unwrap();
    assert_wal_empty(&uri, &dir_id, shard).await;
}

#[tokio::test]
async fn test_v2_1_put_accepts_null_struct() {
    let [base, bad, _] = rows("meta", struct_a);
    let (ds, _uri, _dir_id, _tmp) = write_table(base, LanceFileVersion::V2_1).await;
    let w = open_writer(&ds, Uuid::new_v4(), true).await;
    w.put(vec![bad]).await.unwrap();
    w.close().await.unwrap();

    let got = scan_by_id(ds, None).await;
    assert_eq!(ids(&got), &[1, 2]);
    assert!(got["meta"].is_null(1));
}
