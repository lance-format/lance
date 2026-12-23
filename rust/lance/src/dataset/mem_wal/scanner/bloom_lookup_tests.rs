// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! End-to-end MemWAL bloom filter hashing and literal coercion tests.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Int16Array, Int32Array, LargeBinaryArray,
    LargeStringArray, RecordBatch, RecordBatchIterator, StringArray, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use datafusion::common::ScalarValue;
use datafusion::physical_plan::displayable;
use lance_core::utils::bloomfilter::sbbf::Sbbf;
use lance_io::object_store::ObjectStore;
use uuid::Uuid;

use super::{LsmDataSourceCollector, LsmPointLookupPlanner, ShardSnapshot};
use crate::dataset::mem_wal::TOMBSTONE;
use crate::dataset::mem_wal::index::IndexStore;
use crate::dataset::mem_wal::manifest::ShardManifestStore;
use crate::dataset::mem_wal::memtable::MemTable;
use crate::dataset::mem_wal::memtable::flush::MemTableFlusher;
use crate::dataset::mem_wal::util::shard_base_path;
use crate::dataset::{Dataset, WriteParams};

fn pk_field(name: &str, data_type: DataType) -> Field {
    let mut meta = HashMap::new();
    meta.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    Field::new(name, data_type, false).with_metadata(meta)
}

fn with_tombstone_schema(base: &ArrowSchema) -> Arc<ArrowSchema> {
    let mut fields: Vec<Field> = base.fields().iter().map(|f| f.as_ref().clone()).collect();
    fields.push(Field::new(TOMBSTONE, DataType::Boolean, false));
    Arc::new(ArrowSchema::new(fields))
}

fn with_tombstone_col(batch: &RecordBatch, tombstones: &[bool]) -> RecordBatch {
    let schema = with_tombstone_schema(batch.schema().as_ref());
    let mut cols: Vec<ArrayRef> = batch.columns().to_vec();
    cols.push(Arc::new(BooleanArray::from(tombstones.to_vec())));
    RecordBatch::try_new(schema, cols).unwrap()
}

fn string_col_values(batch: &RecordBatch, col: &str) -> Vec<String> {
    let arr = batch.column_by_name(col).unwrap().as_string::<i32>();
    (0..arr.len()).map(|i| arr.value(i).to_string()).collect()
}

fn tombstone_at_zero(batch: &RecordBatch) -> bool {
    batch
        .column_by_name(TOMBSTONE)
        .unwrap()
        .as_boolean()
        .value(0)
}

async fn write_dataset(uri: &str, batch: RecordBatch) -> Arc<Dataset> {
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);
    Arc::new(
        Dataset::write(reader, uri, Some(WriteParams::default()))
            .await
            .unwrap(),
    )
}

struct FlushedFixture {
    planner: LsmPointLookupPlanner,
    _temp_dir: tempfile::TempDir,
}

async fn build_flushed_fixture_with_bloom_override(
    pk_columns: Vec<(&str, DataType)>,
    base_batch: RecordBatch,
    gen1_batch: RecordBatch,
    bloom_override: Option<Arc<Sbbf>>,
) -> FlushedFixture {
    let temp_dir = tempfile::tempdir().unwrap();
    let base_uri = format!("file://{}", temp_dir.path().display());
    let (store, base_path) = ObjectStore::from_uri(&base_uri).await.unwrap();

    let base_schema = base_batch.schema();
    let base_dataset = write_dataset(&base_uri, base_batch).await;

    let shard_id = Uuid::new_v4();
    let manifest_store = Arc::new(ShardManifestStore::new(
        store.clone(),
        &base_path,
        "",
        shard_id,
        2,
    ));
    let (epoch, _) = manifest_store.claim_epoch(0).await.unwrap();

    let pk_field_ids: Vec<i32> = (0..pk_columns.len() as i32).collect();
    let mt_schema = gen1_batch.schema();
    let mut memtable = MemTable::new(mt_schema, 1, pk_field_ids).unwrap();
    let mut indexes = IndexStore::new();
    let pk_specs: Vec<(String, i32)> = pk_columns
        .iter()
        .enumerate()
        .map(|(idx, (name, _))| ((*name).to_string(), idx as i32))
        .collect();
    indexes.enable_pk_index(&pk_specs);
    memtable.set_indexes_arc(Arc::new(indexes));
    memtable.insert(gen1_batch).await.unwrap();

    let flusher = MemTableFlusher::new(
        store.clone(),
        base_path.clone(),
        base_uri,
        "",
        shard_id,
        manifest_store,
    );
    let flushed = flusher
        .flush(&memtable, epoch, 1, memtable.global_end())
        .await
        .unwrap();

    let bloom = match bloom_override {
        Some(bf) => bf,
        None => {
            let bloom_path = shard_base_path(&base_path, "", &shard_id)
                .join(flushed.sstable.path.as_str())
                .join("bloom_filter.bin");
            let bloom_bytes = store.read_one_all(&bloom_path).await.unwrap();
            Arc::new(Sbbf::new(&bloom_bytes).unwrap())
        }
    };

    let snapshot = ShardSnapshot::new(shard_id)
        .with_current_generation(2)
        .with_sstable(1, flushed.sstable.path);
    let collector = LsmDataSourceCollector::new(base_dataset, vec![snapshot]);
    let pk_names = pk_columns
        .iter()
        .map(|(name, _)| (*name).to_string())
        .collect();
    let planner = LsmPointLookupPlanner::new(collector, pk_names, base_schema)
        .unwrap()
        .with_bloom_filter(1, bloom);

    FlushedFixture {
        planner,
        _temp_dir: temp_dir,
    }
}

async fn build_flushed_fixture(
    pk_columns: Vec<(&str, DataType)>,
    base_batch: RecordBatch,
    gen1_batch: RecordBatch,
) -> FlushedFixture {
    build_flushed_fixture_with_bloom_override(pk_columns, base_batch, gen1_batch, None).await
}

fn single_pk_batch(pk_type: DataType, pk_arr: ArrayRef, names: &[&str]) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![
        pk_field("pk", pk_type),
        Field::new("name", DataType::Utf8, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![pk_arr, Arc::new(StringArray::from(names.to_vec()))],
    )
    .unwrap()
}

#[tokio::test]
async fn test_flushed_bloom_filter_roundtrip_all_non_legacy_pk_types() {
    type SinglePkCase = (
        &'static str,
        DataType,
        ArrayRef,
        ArrayRef,
        Vec<bool>,
        ScalarValue,
        ScalarValue,
        Option<ScalarValue>,
    );
    let single_cases: Vec<SinglePkCase> = vec![
        (
            "uint64",
            DataType::UInt64,
            Arc::new(UInt64Array::from(vec![1_u64, 2, 3])),
            Arc::new(UInt64Array::from(vec![2_u64, 3, 10])),
            vec![false, true, false],
            ScalarValue::UInt64(Some(2)),
            ScalarValue::UInt64(Some(3)),
            Some(ScalarValue::UInt64(Some(10))),
        ),
        (
            "large_utf8",
            DataType::LargeUtf8,
            Arc::new(LargeStringArray::from(vec!["k1", "k2", "k3"])),
            Arc::new(LargeStringArray::from(vec!["k2", "k3", "k10"])),
            vec![false, true, false],
            ScalarValue::LargeUtf8(Some("k2".to_string())),
            ScalarValue::LargeUtf8(Some("k3".to_string())),
            Some(ScalarValue::LargeUtf8(Some("k10".to_string()))),
        ),
        (
            "large_binary",
            DataType::LargeBinary,
            Arc::new(LargeBinaryArray::from_vec(vec![
                b"k1".as_slice(),
                b"k2".as_slice(),
                b"k3".as_slice(),
            ])),
            Arc::new(LargeBinaryArray::from_vec(vec![
                b"k2".as_slice(),
                b"k3".as_slice(),
                b"k10".as_slice(),
            ])),
            vec![false, true, false],
            ScalarValue::LargeBinary(Some(b"k2".to_vec())),
            ScalarValue::LargeBinary(Some(b"k3".to_vec())),
            Some(ScalarValue::LargeBinary(Some(b"k10".to_vec()))),
        ),
        (
            "int16",
            DataType::Int16,
            Arc::new(Int16Array::from(vec![1_i16, 2, 3])),
            Arc::new(Int16Array::from(vec![2_i16, 3, 10])),
            vec![false, true, false],
            ScalarValue::Int16(Some(2)),
            ScalarValue::Int16(Some(3)),
            Some(ScalarValue::Int16(Some(10))),
        ),
        (
            "boolean",
            DataType::Boolean,
            Arc::new(BooleanArray::from(vec![false, true])),
            Arc::new(BooleanArray::from(vec![false, true])),
            vec![false, true],
            ScalarValue::Boolean(Some(false)),
            ScalarValue::Boolean(Some(true)),
            None,
        ),
    ];

    for (label, dt, base_pk, gen1_pk, tombstones, updated_key, deleted_key, new_key) in single_cases
    {
        let base_names: Vec<&str> = if base_pk.len() == 2 {
            vec!["base_2", "base_3"]
        } else {
            vec!["base_1", "base_2", "base_3"]
        };
        let gen1_names: Vec<&str> = if gen1_pk.len() == 2 {
            vec!["gen1_2", "del_3"]
        } else {
            vec!["gen1_2", "del_3", "gen1_10"]
        };
        let base_batch = single_pk_batch(dt.clone(), base_pk, &base_names);
        let gen1_batch = with_tombstone_col(
            &single_pk_batch(dt.clone(), gen1_pk, &gen1_names),
            &tombstones,
        );

        let fixture = build_flushed_fixture(vec![("pk", dt)], base_batch, gen1_batch).await;

        let updated = fixture
            .planner
            .lookup(std::slice::from_ref(&updated_key), None)
            .await
            .unwrap()
            .unwrap_or_else(|| panic!("{label}: updated key missing"));
        assert_eq!(
            string_col_values(&updated, "name"),
            vec!["gen1_2"],
            "{label}"
        );

        let deleted = fixture
            .planner
            .lookup(std::slice::from_ref(&deleted_key), None)
            .await
            .unwrap();
        assert!(
            deleted.is_none(),
            "{label}: tombstone must not resurrect base row"
        );

        let deleted_keep = fixture
            .planner
            .lookup_keep_tombstone(std::slice::from_ref(&deleted_key), None)
            .await
            .unwrap()
            .unwrap_or_else(|| panic!("{label}: keep_tombstone dropped deleted row"));
        assert!(tombstone_at_zero(&deleted_keep), "{label}");

        let mut many_keys = vec![updated_key, deleted_key];
        let mut expected_names = vec!["gen1_2".to_string()];
        if let Some(nk) = new_key {
            let found = fixture
                .planner
                .lookup(std::slice::from_ref(&nk), None)
                .await
                .unwrap()
                .unwrap_or_else(|| panic!("{label}: new key missing"));
            assert_eq!(
                string_col_values(&found, "name"),
                vec!["gen1_10"],
                "{label}"
            );
            many_keys.push(nk);
            expected_names.push("gen1_10".to_string());
        }
        let many = fixture.planner.lookup_many(&many_keys, None).await.unwrap();
        let mut got_names = string_col_values(&many, "name");
        got_names.sort();
        expected_names.sort();
        assert_eq!(got_names, expected_names, "{label}");
    }

    // Composite key: (UInt32, LargeUtf8)
    let comp_schema = Arc::new(ArrowSchema::new(vec![
        pk_field("a", DataType::UInt32),
        pk_field("b", DataType::LargeUtf8),
        Field::new("name", DataType::Utf8, true),
    ]));
    let base_comp = RecordBatch::try_new(
        comp_schema.clone(),
        vec![
            Arc::new(UInt32Array::from(vec![1_u32, 2, 3])),
            Arc::new(LargeStringArray::from(vec!["x", "y", "z"])),
            Arc::new(StringArray::from(vec!["base_1", "base_2", "base_3"])),
        ],
    )
    .unwrap();
    let gen1_comp = with_tombstone_col(
        &RecordBatch::try_new(
            comp_schema,
            vec![
                Arc::new(UInt32Array::from(vec![2_u32, 3, 10])),
                Arc::new(LargeStringArray::from(vec!["y", "z", "n"])),
                Arc::new(StringArray::from(vec!["gen1_2", "del_3", "gen1_10"])),
            ],
        )
        .unwrap(),
        &[false, true, false],
    );
    let comp_fixture = build_flushed_fixture(
        vec![("a", DataType::UInt32), ("b", DataType::LargeUtf8)],
        base_comp,
        gen1_comp,
    )
    .await;

    let upd = comp_fixture
        .planner
        .lookup(
            &[
                ScalarValue::UInt32(Some(2)),
                ScalarValue::LargeUtf8(Some("y".to_string())),
            ],
            None,
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(string_col_values(&upd, "name"), vec!["gen1_2"]);

    let new_row = comp_fixture
        .planner
        .lookup(
            &[
                ScalarValue::UInt32(Some(10)),
                ScalarValue::LargeUtf8(Some("n".to_string())),
            ],
            None,
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(string_col_values(&new_row, "name"), vec!["gen1_10"]);

    let del = comp_fixture
        .planner
        .lookup(
            &[
                ScalarValue::UInt32(Some(3)),
                ScalarValue::LargeUtf8(Some("z".to_string())),
            ],
            None,
        )
        .await
        .unwrap();
    assert!(del.is_none());

    let del_keep = comp_fixture
        .planner
        .lookup_keep_tombstone(
            &[
                ScalarValue::UInt32(Some(3)),
                ScalarValue::LargeUtf8(Some("z".to_string())),
            ],
            None,
        )
        .await
        .unwrap()
        .unwrap();
    assert!(tombstone_at_zero(&del_keep));
}

async fn build_int32_coercion_fixture() -> FlushedFixture {
    let base = single_pk_batch(
        DataType::Int32,
        Arc::new(Int32Array::from(vec![1_i32, 2, 3, 4])),
        &["base_1", "base_2", "base_3", "base_4"],
    );
    let gen1 = with_tombstone_col(
        &single_pk_batch(
            DataType::Int32,
            Arc::new(Int32Array::from(vec![2_i32, 3, 10])),
            &["gen1_2", "del_3", "gen1_10"],
        ),
        &[false, true, false],
    );
    build_flushed_fixture(vec![("pk", DataType::Int32)], base, gen1).await
}

#[tokio::test]
async fn test_point_lookup_bloom_filter_coerced_literals_and_tombstones() {
    let fixture = build_int32_coercion_fixture().await;

    let new_row = fixture
        .planner
        .lookup(&[ScalarValue::Int64(Some(10))], None)
        .await
        .unwrap()
        .expect("coerced Int64 lookup must find gen1 row 10");
    assert_eq!(string_col_values(&new_row, "name"), vec!["gen1_10"]);

    let updated = fixture
        .planner
        .lookup(&[ScalarValue::Int64(Some(2))], None)
        .await
        .unwrap()
        .expect("coerced Int64 lookup must find updated row 2");
    assert_eq!(string_col_values(&updated, "name"), vec!["gen1_2"]);

    let deleted = fixture
        .planner
        .lookup(&[ScalarValue::Int64(Some(3))], None)
        .await
        .unwrap();
    assert!(
        deleted.is_none(),
        "coerced Int64 lookup must not resurrect deleted row 3"
    );

    let deleted_keep = fixture
        .planner
        .lookup_keep_tombstone(&[ScalarValue::Int64(Some(3))], None)
        .await
        .unwrap()
        .expect("coerced lookup_keep_tombstone must return tombstone");
    assert!(tombstone_at_zero(&deleted_keep));

    let many = fixture
        .planner
        .lookup_many(
            &[
                ScalarValue::Int64(Some(2)),
                ScalarValue::UInt64(Some(3)),
                ScalarValue::Int64(Some(10)),
            ],
            None,
        )
        .await
        .unwrap();
    let mut names = string_col_values(&many, "name");
    names.sort();
    assert_eq!(names, vec!["gen1_10", "gen1_2"]);

    let base_row = fixture
        .planner
        .lookup(&[ScalarValue::Int64(Some(1))], None)
        .await
        .unwrap()
        .expect("base row 1 must be found");
    assert_eq!(string_col_values(&base_row, "name"), vec!["base_1"]);

    let coerced_plan = fixture
        .planner
        .plan_lookup(&[ScalarValue::Int64(Some(1))], None)
        .await
        .unwrap();
    let coerced_plan_str = format!("{}", displayable(coerced_plan.as_ref()).indent(true));
    assert!(
        coerced_plan_str.contains("BloomFilterGuardExec"),
        "coercible lookup should keep BloomFilterGuardExec: {coerced_plan_str}"
    );
}

#[tokio::test]
async fn test_point_lookup_bloom_filter_coerced_string_binary_and_composite_keys() {
    // Utf8 PK queried with Utf8View and LargeUtf8.
    let utf8_base = single_pk_batch(
        DataType::Utf8,
        Arc::new(StringArray::from(vec!["k1"])),
        &["base_k1"],
    );
    let utf8_gen1 = with_tombstone_col(
        &single_pk_batch(
            DataType::Utf8,
            Arc::new(StringArray::from(vec!["k1"])),
            &["gen1_k1"],
        ),
        &[false],
    );
    let utf8_fixture =
        build_flushed_fixture(vec![("pk", DataType::Utf8)], utf8_base, utf8_gen1).await;
    for lit in [
        ScalarValue::Utf8View(Some("k1".to_string())),
        ScalarValue::LargeUtf8(Some("k1".to_string())),
    ] {
        let row = utf8_fixture
            .planner
            .lookup(std::slice::from_ref(&lit), None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(string_col_values(&row, "name"), vec!["gen1_k1"]);
    }

    // Binary PK queried with BinaryView (coerced) and LargeBinary (fail-open).
    let bin_base = single_pk_batch(
        DataType::Binary,
        Arc::new(BinaryArray::from_vec(vec![b"k1".as_slice()])),
        &["base_k1"],
    );
    let bin_gen1 = with_tombstone_col(
        &single_pk_batch(
            DataType::Binary,
            Arc::new(BinaryArray::from_vec(vec![b"k1".as_slice()])),
            &["gen1_k1"],
        ),
        &[false],
    );
    let bin_fixture =
        build_flushed_fixture(vec![("pk", DataType::Binary)], bin_base, bin_gen1).await;
    for lit in [
        ScalarValue::BinaryView(Some(b"k1".to_vec())),
        ScalarValue::LargeBinary(Some(b"k1".to_vec())),
    ] {
        let row = bin_fixture
            .planner
            .lookup(std::slice::from_ref(&lit), None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(string_col_values(&row, "name"), vec!["gen1_k1"]);
    }

    // Composite (Int32, UInt16) PK queried with (Int64, UInt64).
    let comp_schema = Arc::new(ArrowSchema::new(vec![
        pk_field("a", DataType::Int32),
        pk_field("b", DataType::UInt16),
        Field::new("name", DataType::Utf8, true),
    ]));
    let comp_base = RecordBatch::try_new(
        comp_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1_i32])),
            Arc::new(UInt16Array::from(vec![7_u16])),
            Arc::new(StringArray::from(vec!["base_1_7"])),
        ],
    )
    .unwrap();
    let comp_gen1 = with_tombstone_col(
        &RecordBatch::try_new(
            comp_schema,
            vec![
                Arc::new(Int32Array::from(vec![1_i32])),
                Arc::new(UInt16Array::from(vec![7_u16])),
                Arc::new(StringArray::from(vec!["gen1_1_7"])),
            ],
        )
        .unwrap(),
        &[false],
    );
    let comp_fixture = build_flushed_fixture(
        vec![("a", DataType::Int32), ("b", DataType::UInt16)],
        comp_base,
        comp_gen1,
    )
    .await;
    let row = comp_fixture
        .planner
        .lookup(
            &[ScalarValue::Int64(Some(1)), ScalarValue::UInt64(Some(7))],
            None,
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(string_col_values(&row, "name"), vec!["gen1_1_7"]);
}

#[tokio::test]
async fn test_point_lookup_bloom_filter_non_coercible_literals_fail_open() {
    let fixture = build_int32_coercion_fixture().await;

    let float_hit = fixture
        .planner
        .lookup(&[ScalarValue::Float64(Some(2.0))], None)
        .await
        .unwrap()
        .expect("Float64(2.0) must fail open and match updated gen1 row 2");
    assert_eq!(string_col_values(&float_hit, "name"), vec!["gen1_2"]);

    assert!(
        fixture
            .planner
            .lookup(&[ScalarValue::Float64(Some(1.9))], None)
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        fixture
            .planner
            .lookup(&[ScalarValue::Int64(Some(i64::MAX))], None)
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        fixture
            .planner
            .lookup(&[ScalarValue::Int64(None)], None)
            .await
            .unwrap()
            .is_none()
    );

    let float_plan = fixture
        .planner
        .plan_lookup(&[ScalarValue::Float64(Some(2.0))], None)
        .await
        .unwrap();
    let float_plan_str = format!("{}", displayable(float_plan.as_ref()).indent(true));
    assert!(
        !float_plan_str.contains("BloomFilterGuardExec"),
        "non-coercible Float64(2.0) must skip BloomFilterGuardExec: {float_plan_str}"
    );

    let coerced_plan = fixture
        .planner
        .plan_lookup(&[ScalarValue::Int64(Some(2))], None)
        .await
        .unwrap();
    let coerced_plan_str = format!("{}", displayable(coerced_plan.as_ref()).indent(true));
    assert!(
        coerced_plan_str.contains("BloomFilterGuardExec"),
        "coercible Int64(2) must keep BloomFilterGuardExec: {coerced_plan_str}"
    );
}

mod legacy;
