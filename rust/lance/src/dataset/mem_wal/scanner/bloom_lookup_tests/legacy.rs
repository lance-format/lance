// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{Int8Array, UInt8Array};

use super::*;

fn build_legacy_bloom_filter(batch: &RecordBatch, pk_indices: &[usize]) -> Arc<Sbbf> {
    use std::hash::{Hash, Hasher};

    let mut bf = Sbbf::with_ndv_fpp(100, 0.01).unwrap();
    for row_idx in 0..batch.num_rows() {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for &col_idx in pk_indices {
            let col = batch.column(col_idx);
            let is_null = col.is_null(row_idx);
            is_null.hash(&mut hasher);
            if !is_null {
                if let Some(arr) = col.as_any().downcast_ref::<Int32Array>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<arrow_array::Int64Array>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
                    arr.value(row_idx).hash(&mut hasher);
                } else if let Some(arr) = col.as_any().downcast_ref::<BinaryArray>() {
                    arr.value(row_idx).hash(&mut hasher);
                }
            }
        }
        bf.insert_hash(hasher.finish());
    }
    Arc::new(bf)
}

fn find_bloom_guard(
    plan: &Arc<dyn datafusion::physical_plan::ExecutionPlan>,
) -> Option<&super::super::exec::BloomFilterGuardExec> {
    if let Some(guard) = plan.downcast_ref::<super::super::exec::BloomFilterGuardExec>() {
        return Some(guard);
    }
    for child in plan.children() {
        if let Some(found) = find_bloom_guard(child) {
            return Some(found);
        }
    }
    None
}

#[tokio::test]
async fn test_point_lookup_reads_legacy_pre_fix_bloom_filters() {
    type LegacyCase = (
        &'static str,
        DataType,
        ArrayRef,
        ArrayRef,
        Vec<bool>,
        ScalarValue,
        ScalarValue,
        Option<ScalarValue>,
    );
    let cases: Vec<LegacyCase> = vec![
        (
            "int8",
            DataType::Int8,
            Arc::new(Int8Array::from(vec![1_i8, 2, 3])),
            Arc::new(Int8Array::from(vec![2_i8, 3, 10])),
            vec![false, true, false],
            ScalarValue::Int8(Some(2)),
            ScalarValue::Int8(Some(3)),
            Some(ScalarValue::Int8(Some(10))),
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
            "uint8",
            DataType::UInt8,
            Arc::new(UInt8Array::from(vec![1_u8, 2, 3])),
            Arc::new(UInt8Array::from(vec![2_u8, 3, 10])),
            vec![false, true, false],
            ScalarValue::UInt8(Some(2)),
            ScalarValue::UInt8(Some(3)),
            Some(ScalarValue::UInt8(Some(10))),
        ),
        (
            "uint16",
            DataType::UInt16,
            Arc::new(UInt16Array::from(vec![1_u16, 2, 3])),
            Arc::new(UInt16Array::from(vec![2_u16, 3, 10])),
            vec![false, true, false],
            ScalarValue::UInt16(Some(2)),
            ScalarValue::UInt16(Some(3)),
            Some(ScalarValue::UInt16(Some(10))),
        ),
        (
            "uint32",
            DataType::UInt32,
            Arc::new(UInt32Array::from(vec![1_u32, 2, 3])),
            Arc::new(UInt32Array::from(vec![2_u32, 3, 10])),
            vec![false, true, false],
            ScalarValue::UInt32(Some(2)),
            ScalarValue::UInt32(Some(3)),
            Some(ScalarValue::UInt32(Some(10))),
        ),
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
            "boolean",
            DataType::Boolean,
            Arc::new(BooleanArray::from(vec![false, true])),
            Arc::new(BooleanArray::from(vec![false, true])),
            vec![false, true],
            ScalarValue::Boolean(Some(false)),
            ScalarValue::Boolean(Some(true)),
            None,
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
    ];

    for (label, dt, base_pk, gen1_pk, tombstones, updated_key, deleted_key, new_key) in cases {
        let base_names: Vec<&str> = if base_pk.len() == 2 {
            vec!["base_a", "base_b"]
        } else {
            vec!["base_1", "base_a", "base_b"]
        };
        let gen1_names: Vec<&str> = if gen1_pk.len() == 2 {
            vec!["gen1_a", "del_b"]
        } else {
            vec!["gen1_a", "del_b", "gen1_c"]
        };
        let base_batch = single_pk_batch(dt.clone(), base_pk, &base_names);
        let gen1_batch = with_tombstone_col(
            &single_pk_batch(dt.clone(), gen1_pk, &gen1_names),
            &tombstones,
        );
        let legacy_bloom = build_legacy_bloom_filter(&gen1_batch, &[0]);
        let fixture = build_flushed_fixture_with_bloom_override(
            vec![("pk", dt.clone())],
            base_batch.clone(),
            gen1_batch.clone(),
            Some(legacy_bloom),
        )
        .await;

        let updated = fixture
            .planner
            .lookup(std::slice::from_ref(&updated_key), None)
            .await
            .unwrap()
            .unwrap_or_else(|| panic!("{label}: updated key returned None on legacy bloom"));
        assert_eq!(
            string_col_values(&updated, "name"),
            vec!["gen1_a"],
            "{label}"
        );

        let deleted = fixture
            .planner
            .lookup(std::slice::from_ref(&deleted_key), None)
            .await
            .unwrap();
        assert!(
            deleted.is_none(),
            "{label}: tombstone resurrected base row on legacy bloom"
        );
        let deleted_keep = fixture
            .planner
            .lookup_keep_tombstone(std::slice::from_ref(&deleted_key), None)
            .await
            .unwrap()
            .unwrap_or_else(|| panic!("{label}: keep_tombstone dropped deleted row"));
        assert!(tombstone_at_zero(&deleted_keep), "{label}");

        let mut many_keys = vec![updated_key, deleted_key];
        let mut expected_names = vec!["gen1_a".to_string()];
        if let Some(nk) = new_key {
            let found = fixture
                .planner
                .lookup(std::slice::from_ref(&nk), None)
                .await
                .unwrap()
                .unwrap_or_else(|| panic!("{label}: new key missing on legacy bloom"));
            assert_eq!(string_col_values(&found, "name"), vec!["gen1_c"], "{label}");
            many_keys.push(nk);
            expected_names.push("gen1_c".to_string());
        }
        let many = fixture.planner.lookup_many(&many_keys, None).await.unwrap();
        let mut got_names = string_col_values(&many, "name");
        got_names.sort();
        expected_names.sort();
        assert_eq!(got_names, expected_names, "{label}");

        if label == "uint64" {
            let coerced = fixture
                .planner
                .lookup(&[ScalarValue::Int64(Some(2))], None)
                .await
                .unwrap()
                .expect("coerced Int64(2) must hit legacy UInt64 bloom");
            assert_eq!(string_col_values(&coerced, "name"), vec!["gen1_a"]);

            let new_fixture = build_flushed_fixture(vec![("pk", dt)], base_batch, gen1_batch).await;
            let mut skipped = 0usize;
            for absent in 1000_u64..1050 {
                let plan = new_fixture
                    .planner
                    .plan_lookup(&[ScalarValue::UInt64(Some(absent))], None)
                    .await
                    .unwrap();
                let guard = find_bloom_guard(&plan).expect("expected BloomFilterGuardExec");
                if !guard.might_contain() {
                    skipped += 1;
                }
            }
            assert!(
                skipped >= 45,
                "new UInt64 bloom should skip >= 45/50 absent keys, skipped {skipped}"
            );
        } else if label == "large_utf8" {
            let coerced = fixture
                .planner
                .lookup(&[ScalarValue::Utf8(Some("k2".to_string()))], None)
                .await
                .unwrap()
                .expect("coerced Utf8(k2) must hit legacy LargeUtf8 bloom");
            assert_eq!(string_col_values(&coerced, "name"), vec!["gen1_a"]);

            let new_fixture = build_flushed_fixture(vec![("pk", dt)], base_batch, gen1_batch).await;
            let mut skipped = 0usize;
            for absent in 1000..1050 {
                let plan = new_fixture
                    .planner
                    .plan_lookup(
                        &[ScalarValue::LargeUtf8(Some(format!("absent_{absent}")))],
                        None,
                    )
                    .await
                    .unwrap();
                let guard = find_bloom_guard(&plan).expect("expected BloomFilterGuardExec");
                if !guard.might_contain() {
                    skipped += 1;
                }
            }
            assert!(
                skipped >= 45,
                "new LargeUtf8 bloom should skip >= 45/50 absent keys, skipped {skipped}"
            );
        }
    }

    // Composite key (Int32, UInt64) with legacy bloom filter.
    let comp_schema = Arc::new(ArrowSchema::new(vec![
        pk_field("a", DataType::Int32),
        pk_field("b", DataType::UInt64),
        Field::new("name", DataType::Utf8, true),
    ]));
    let comp_base = RecordBatch::try_new(
        comp_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1_i32, 2, 3])),
            Arc::new(UInt64Array::from(vec![10_u64, 20, 30])),
            Arc::new(StringArray::from(vec!["base_1", "base_2", "base_3"])),
        ],
    )
    .unwrap();
    let comp_gen1 = with_tombstone_col(
        &RecordBatch::try_new(
            comp_schema,
            vec![
                Arc::new(Int32Array::from(vec![2_i32, 3, 4])),
                Arc::new(UInt64Array::from(vec![20_u64, 30, 40])),
                Arc::new(StringArray::from(vec!["gen1_2", "del_3", "gen1_4"])),
            ],
        )
        .unwrap(),
        &[false, true, false],
    );
    let comp_legacy_bloom = build_legacy_bloom_filter(&comp_gen1, &[0, 1]);
    let comp_fixture = build_flushed_fixture_with_bloom_override(
        vec![("a", DataType::Int32), ("b", DataType::UInt64)],
        comp_base,
        comp_gen1,
        Some(comp_legacy_bloom),
    )
    .await;

    for key in [
        [ScalarValue::Int32(Some(2)), ScalarValue::UInt64(Some(20))],
        [ScalarValue::Int64(Some(2)), ScalarValue::Int64(Some(20))],
    ] {
        let upd = comp_fixture
            .planner
            .lookup(&key, None)
            .await
            .unwrap()
            .expect("composite updated key missing on legacy bloom");
        assert_eq!(string_col_values(&upd, "name"), vec!["gen1_2"]);
    }
    let del = comp_fixture
        .planner
        .lookup(
            &[ScalarValue::Int32(Some(3)), ScalarValue::UInt64(Some(30))],
            None,
        )
        .await
        .unwrap();
    assert!(del.is_none(), "composite tombstone resurrected base row");
    let ins = comp_fixture
        .planner
        .lookup(
            &[ScalarValue::Int64(Some(4)), ScalarValue::Int64(Some(40))],
            None,
        )
        .await
        .unwrap()
        .expect("composite inserted key missing on legacy bloom");
    assert_eq!(string_col_values(&ins, "name"), vec!["gen1_4"]);

    let absent_plan = comp_fixture
        .planner
        .plan_lookup(
            &[ScalarValue::Int32(Some(999)), ScalarValue::UInt64(Some(20))],
            None,
        )
        .await
        .unwrap();
    let absent_guard = find_bloom_guard(&absent_plan).expect("expected BloomFilterGuardExec");
    assert!(
        !absent_guard.might_contain(),
        "absent composite Int32 prefix must still skip legacy bloom"
    );
}
