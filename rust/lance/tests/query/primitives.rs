// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::datatypes::*;
use arrow_array::{
    ArrayRef, BinaryArray, BinaryViewArray, Float16Array, Float32Array, Float64Array, Int32Array,
    LargeBinaryArray, LargeStringArray, ListArray, RecordBatch, RecordBatchIterator, StringArray,
    StringViewArray,
};
use arrow_schema::DataType;
use half::f16;
use lance::Dataset;
use lance::dataset::optimize::{CompactionOptions, compact_files};
use lance::dataset::{InsertBuilder, WriteMode, WriteParams};

use lance::index::DatasetIndexExt;
use lance_datagen::{ArrayGeneratorExt, RowCount, array, gen_batch};
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;

use super::{
    assert_filter_ids, assert_filter_ids_with_and_without_index, test_filter, test_scan, test_take,
};
use crate::utils::DatasetTestCases;

#[tokio::test]
async fn test_query_bool() {
    let completed_cases = AtomicUsize::new(0);
    let batch = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col(
            "value",
            array::cycle_bool(vec![true, false]).with_random_nulls(0.1),
        )
        .into_batch_rows(RowCount::from(60))
        .unwrap();
    DatasetTestCases::from_data(batch)
        .with_index_types(
            "value",
            // TODO: fix bug with bitmap and btree https://github.com/lancedb/lance/issues/4756
            // TODO: fix bug with zone map https://github.com/lancedb/lance/issues/4758
            // TODO: Add boolean to bloom filter supported types https://github.com/lancedb/lance/issues/4757
            // [None, Some(IndexType::Bitmap), Some(IndexType::BTree), Some(IndexType::BloomFilter), Some(IndexType::ZoneMap)],
            [None],
        )
        .run(|ds: Dataset, original: RecordBatch| {
            let completed_cases = &completed_cases;
            async move {
                test_scan(&original, &ds).await;
                test_take(&original, &ds).await;
                test_filter(&original, &ds, "value").await;
                test_filter(&original, &ds, "NOT value").await;
                completed_cases.fetch_add(1, Ordering::Relaxed);
            }
        })
        .await;
    assert_eq!(
        completed_cases.load(Ordering::Relaxed),
        6,
        "expected both fragmentation modes with all three deletion states"
    );
}

// The typed tests below shard the fragmentation × deletion states across their
// value types: those states change row addressing, which is the same for every
// type, so each index still meets every state while every type meets every index.
#[tokio::test]
#[rstest::rstest]
#[case::int8(DataType::Int8, 0)]
#[case::int16(DataType::Int16, 1)]
#[case::int32(DataType::Int32, 2)]
#[case::int64(DataType::Int64, 3)]
#[case::uint8(DataType::UInt8, 0)]
#[case::uint16(DataType::UInt16, 1)]
#[case::uint32(DataType::UInt32, 2)]
#[case::uint64(DataType::UInt64, 3)]
async fn test_query_integer(#[case] data_type: DataType, #[case] shard: usize) {
    let batch = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", array::rand_type(&data_type).with_random_nulls(0.1))
        .into_batch_rows(RowCount::from(60))
        .unwrap();
    DatasetTestCases::from_data(batch)
        .with_shard(shard, 4)
        .with_index_types(
            "value",
            [
                None,
                Some(IndexType::Bitmap),
                Some(IndexType::BTree),
                Some(IndexType::BloomFilter),
                Some(IndexType::ZoneMap),
            ],
        )
        .run(|ds: Dataset, original: RecordBatch| async move {
            test_scan(&original, &ds).await;
            test_take(&original, &ds).await;
            test_filter(&original, &ds, "value > 20").await;
            test_filter(&original, &ds, "NOT (value > 20)").await;
            test_filter(&original, &ds, "value IS DISTINCT FROM 20").await;
            test_filter(&original, &ds, "value IS NOT DISTINCT FROM NULL").await;
            test_filter(&original, &ds, "value is null").await;
            test_filter(&original, &ds, "value is not null").await;
            test_filter(&original, &ds, "(value != 0) OR (value < 20)").await;
            test_filter(&original, &ds, "NOT ((value != 0) OR (value < 20))").await;
            test_filter(
                &original,
                &ds,
                "(value != 5) OR ((value != 52) OR (value IS NULL))",
            )
            .await;
            test_filter(
                &original,
                &ds,
                "NOT ((value != 5) OR ((value != 52) OR (value IS NULL)))",
            )
            .await;
            // `id` has no index, so these OR an index search with a refine
            test_filter(&original, &ds, "(value > 20 AND id < 30) OR value < 5").await;
            test_filter(
                &original,
                &ds,
                "(value > 20 AND id < 30) OR (value < 5 AND id >= 30)",
            )
            .await;
            test_filter(
                &original,
                &ds,
                "NOT ((value > 20 AND id < 30) OR value < 5)",
            )
            .await;
        })
        .await
}

/// Regression test: BTree OR on nullable column with value not in index.
///
/// When all non-null values are far from the equality value (e.g. all > 100,
/// query `!= 0`), the BTree's page lookup finds no pages containing that value.
/// Previously, null pages were not consulted for non-IsNull queries, so the
/// null set was empty and `NOT(x = 0)` would incorrectly pass all rows
/// (including NULLs). See also test_search_tracks_nulls_for_absent_value in
/// lance-index for a direct unit test of the BTree fix.
#[tokio::test]
async fn test_btree_nullable_or_with_absent_value() {
    // All non-null values are in [100..160], so value 0 never appears in the index.
    // ~33% of rows are NULL (every 3rd row).
    let value_array: Int32Array = (0..60)
        .map(|i| if i % 3 == 0 { None } else { Some(100 + i) })
        .collect();
    let id_array = Int32Array::from((0..60).collect::<Vec<i32>>());

    let batch = RecordBatch::try_from_iter(vec![
        ("id", Arc::new(id_array) as ArrayRef),
        ("value", Arc::new(value_array) as ArrayRef),
    ])
    .unwrap();

    DatasetTestCases::from_data(batch)
        .with_index_types("value", [Some(IndexType::BTree)])
        .run(|ds: Dataset, original: RecordBatch| async move {
            test_filter(&original, &ds, "(value != 0) OR (value < 5)").await;
            test_filter(&original, &ds, "NOT ((value != 0) OR (value < 5))").await;
            test_filter(&original, &ds, "value != 0").await;
            test_filter(&original, &ds, "NOT (value = 0)").await;
            test_filter(&original, &ds, "value is null").await;
            test_filter(&original, &ds, "value is not null").await;
        })
        .await;
}

/// An OR keeps the scalar index when a branch also filters on an unindexed column:
/// the OR of the index searches finds the candidate rows and the whole OR filters
/// them. Rows appended after the index was built and NULL values are answered too.
#[tokio::test]
async fn test_or_with_refine_uses_scalar_index() {
    let batch = |ids: std::ops::Range<i32>| {
        let value: Int32Array = ids
            .clone()
            .map(|i| if i % 5 == 0 { None } else { Some(i % 10) })
            .collect();
        let size: Int32Array = ids
            .clone()
            .map(|i| if i % 7 == 0 { None } else { Some(i) })
            .collect();
        RecordBatch::try_from_iter(vec![
            (
                "id",
                Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
            ),
            ("value", Arc::new(value) as ArrayRef),
            ("size", Arc::new(size) as ArrayRef),
        ])
        .unwrap()
    };
    let mut ds = InsertBuilder::new("memory://")
        .with_params(&WriteParams {
            max_rows_per_file: 20,
            ..Default::default()
        })
        .execute(vec![batch(0..40)])
        .await
        .unwrap();
    ds.create_index(
        &["value"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    let ds = InsertBuilder::new(Arc::new(ds))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![batch(40..60)])
        .await
        .unwrap();
    assert_eq!(ds.get_fragments().len(), 3);

    for (predicate, expected_ids) in [
        (
            "(value = 3 AND size > 20) OR value = 4",
            &[4, 14, 23, 24, 33, 34, 43, 44, 53, 54][..],
        ),
        (
            "(value = 3 AND size > 20) OR (value = 4 AND size < 20)",
            &[4, 23, 33, 43, 53][..],
        ),
        (
            "(value = 4 AND size IS NULL) OR value IS NULL",
            &[0, 5, 10, 14, 15, 20, 25, 30, 35, 40, 45, 50, 55][..],
        ),
    ] {
        let plan = ds
            .scan()
            .filter(predicate)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            plan.contains("ScalarIndexQuery"),
            "`{predicate}` should use the scalar index, got plan:\n{plan}"
        );
        assert_filter_ids_with_and_without_index(&ds, predicate, expected_ids).await;
    }
    // NOT of an index search with a refine is answered without the index
    assert_filter_ids_with_and_without_index(
        &ds,
        "NOT ((value = 3 AND size > 20) OR value IS NULL)",
        &[
            1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 24, 26, 27, 28, 29, 31,
            32, 34, 36, 37, 38, 39, 41, 42, 44, 46, 47, 48, 49, 51, 52, 54, 56, 57, 58, 59,
        ],
    )
    .await;
}

#[tokio::test]
#[rstest::rstest]
#[case::float16(DataType::Float16, 0)]
#[case::float32(DataType::Float32, 0)]
#[case::float64(DataType::Float64, 1)]
async fn test_query_float(#[case] data_type: DataType, #[case] shard: usize) {
    let batch = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", array::rand_type(&data_type).with_random_nulls(0.1))
        .into_batch_rows(RowCount::from(60))
        .unwrap();
    // BloomFilter is left out for Float16 because that index rejects the type
    // outright. `test_bloom_filter_rejects_float16` pins the rejection so this
    // skip cannot outlive it. The shorter combination list is also why Float32
    // and Float64 hold the two shards and Float16 repeats one.
    let mut index_types = vec![
        None,
        Some(IndexType::BTree),
        Some(IndexType::Bitmap),
        Some(IndexType::ZoneMap),
    ];
    if data_type != DataType::Float16 {
        index_types.push(Some(IndexType::BloomFilter));
    }
    DatasetTestCases::from_data(batch)
        .with_shard(shard, 2)
        .with_index_types("value", index_types)
        .run(|ds: Dataset, original: RecordBatch| async move {
            test_scan(&original, &ds).await;
            test_take(&original, &ds).await;
            test_filter(&original, &ds, "value > 0.5").await;
            test_filter(&original, &ds, "NOT (value > 0.5)").await;
            test_filter(&original, &ds, "value is null").await;
            test_filter(&original, &ds, "value is not null").await;
            test_filter(&original, &ds, "isnan(value)").await;
            test_filter(&original, &ds, "not isnan(value)").await;
        })
        .await
}

/// `test_query_float` runs its Float16 case without `IndexType::BloomFilter`
/// because that index refuses the type. Pin the refusal here so the skip cannot
/// outlive it: once bloom filters accept Float16 this test fails, and whoever
/// makes it pass should drop the skip too.
#[tokio::test]
async fn test_bloom_filter_rejects_float16() {
    let batch = gen_batch()
        .col("value", array::rand_type(&DataType::Float16))
        .into_batch_rows(RowCount::from(16))
        .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://bloom_f16",
        None,
    )
    .await
    .unwrap();

    let err = ds
        .create_index(
            &["value"],
            IndexType::BloomFilter,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .expect_err("bloom filter should still refuse Float16");
    assert!(
        matches!(err, lance::Error::InvalidInput { .. }),
        "unexpected error variant: {err:?}"
    );
    assert!(
        err.to_string().contains("Float16"),
        "error should name the rejected type: {err}"
    );
}

#[tokio::test]
#[rstest::rstest]
#[case::float16(DataType::Float16, 0)]
#[case::float32(DataType::Float32, 0)]
#[case::float64(DataType::Float64, 1)]
async fn test_query_float_special_values(#[case] data_type: DataType, #[case] shard: usize) {
    let value_array: Arc<dyn arrow_array::Array> = match data_type {
        DataType::Float16 => Arc::new(Float16Array::from(vec![
            Some(f16::ZERO),
            Some(f16::NEG_ZERO),
            Some(f16::INFINITY),
            Some(f16::NEG_INFINITY),
            Some(f16::NAN),
            Some(f16::ONE),
            Some(f16::NEG_ONE),
            Some(f16::MIN),
            Some(f16::MAX),
            None,
            Some(-f16::NAN),
        ])),
        DataType::Float32 => Arc::new(Float32Array::from(vec![
            Some(0.0_f32),
            Some(-0.0_f32),
            Some(f32::INFINITY),
            Some(f32::NEG_INFINITY),
            Some(f32::NAN),
            Some(1.0_f32),
            Some(-1.0_f32),
            Some(f32::MIN),
            Some(f32::MAX),
            None,
            Some(-f32::NAN),
        ])),
        DataType::Float64 => Arc::new(Float64Array::from(vec![
            Some(0.0_f64),
            Some(-0.0_f64),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(f64::NAN),
            Some(1.0_f64),
            Some(-1.0_f64),
            Some(f64::MIN),
            Some(f64::MAX),
            None,
            Some(-f64::NAN),
        ])),
        _ => unreachable!(),
    };

    let id_array = Arc::new(Int32Array::from((0..11).collect::<Vec<i32>>()));

    let batch =
        RecordBatch::try_from_iter(vec![("id", id_array as ArrayRef), ("value", value_array)])
            .unwrap();

    // BloomFilter is left out for Float16 for the reason
    // `test_bloom_filter_rejects_float16` pins: that index refuses the type.
    // Float32 and Float64 hold the two shards for the same reason.
    let mut index_types = vec![
        None,
        Some(IndexType::BTree),
        Some(IndexType::Bitmap),
        Some(IndexType::ZoneMap),
    ];
    if data_type != DataType::Float16 {
        index_types.push(Some(IndexType::BloomFilter));
    }

    DatasetTestCases::from_data(batch)
        .with_shard(shard, 2)
        .with_index_types("value", index_types)
        .run(|ds: Dataset, original: RecordBatch| async move {
            test_scan(&original, &ds).await;
            test_take(&original, &ds).await;
            test_filter(&original, &ds, "value is null").await;
            test_filter(&original, &ds, "value is not null").await;
            test_filter(&original, &ds, "isnan(value)").await;
            test_filter(&original, &ds, "not isnan(value)").await;

            // The remaining predicates compare against zero, where DataFusion
            // 54 answers by Arrow's total order: it ranks `-0.0` below `+0.0`
            // instead of treating the two encodings as one number the way
            // IEEE 754 and SQL do. That makes it useless as the reference, so
            // assert the rows. Ids are 0: +0.0, 1: -0.0, 2: +inf, 3: -inf,
            // 4: +NaN, 5: 1.0, 6: -1.0, 7: MIN, 8: MAX, 9: NULL,
            // 10: -NaN. NaN's sign is not part of its value, so both NaNs must
            // compare on the positive side of every finite bound.
            for zero in ["0.0", "-0.0"] {
                assert_filter_ids(&ds, &format!("value < {zero}"), &[3, 6, 7]).await;
                assert_filter_ids(&ds, &format!("value <= {zero}"), &[0, 1, 3, 6, 7]).await;
                assert_filter_ids(&ds, &format!("value = {zero}"), &[0, 1]).await;
                // Null-safe: the NULL row 9 is distinct rather than unknown.
                assert_filter_ids(&ds, &format!("value IS NOT DISTINCT FROM {zero}"), &[0, 1])
                    .await;
                assert_filter_ids(
                    &ds,
                    &format!("value IS DISTINCT FROM {zero}"),
                    &[2, 3, 4, 5, 6, 7, 8, 9, 10],
                )
                .await;
                assert_filter_ids(&ds, &format!("value != {zero}"), &[2, 3, 4, 5, 6, 7, 8, 10])
                    .await;
                assert_filter_ids(&ds, &format!("value > {zero}"), &[2, 4, 5, 8, 10]).await;
                assert_filter_ids(&ds, &format!("value >= {zero}"), &[0, 1, 2, 4, 5, 8, 10]).await;
                // A literal on the left. DataFusion's canonicalizer swaps it back
                // before the rewrite runs, so this pins the answer rather than the
                // mirroring branch, which `a_literal_on_the_left_mirrors_the_operator`
                // owns and which SQL reaches only when the other side is not a
                // bare column.
                assert_filter_ids(&ds, &format!("{zero} > value"), &[3, 6, 7]).await;
                // BETWEEN only works because the simplifier expands it into two
                // comparisons before the rewrite runs.
                assert_filter_ids(&ds, &format!("value BETWEEN {zero} AND {zero}"), &[0, 1]).await;
                assert_filter_ids(
                    &ds,
                    &format!("value NOT BETWEEN {zero} AND {zero}"),
                    &[2, 3, 4, 5, 6, 7, 8, 10],
                )
                .await;
                // A two-sided bound excludes both NaNs without its own
                // negative-NaN ranges, which is what keeps it one index range.
                assert_filter_ids(&ds, &format!("value BETWEEN -1.0 AND {zero}"), &[0, 1, 6]).await;
                // An infinite lower bound is still the one that excludes -NaN.
                assert_filter_ids(
                    &ds,
                    &format!("value BETWEEN CAST('-inf' AS DOUBLE) AND {zero}"),
                    &[0, 1, 3, 6, 7],
                )
                .await;
                assert_filter_ids(&ds, &format!("value > {zero} AND value <= 1.0"), &[5]).await;
                assert_filter_ids(
                    &ds,
                    &format!("NOT (value >= -1.0 AND value <= {zero})"),
                    &[2, 3, 4, 5, 7, 8, 10],
                )
                .await;
                // An IN list gains the encoding it does not spell out.
                assert_filter_ids(&ds, &format!("value IN ({zero}, 1.0)"), &[0, 1, 5]).await;
                assert_filter_ids(
                    &ds,
                    &format!("value NOT IN ({zero}, 1.0)"),
                    &[2, 3, 4, 6, 7, 8, 10],
                )
                .await;
                // Composed with NULL logic, where this index layer has broken before.
                assert_filter_ids(
                    &ds,
                    &format!("value != {zero} OR value IS NULL"),
                    &[2, 3, 4, 5, 6, 7, 8, 9, 10],
                )
                .await;
            }
        })
        .await
}

/// Neither zero's nor NaN's sign is part of its value, including when both
/// sides of a comparison are columns or the value is an `array_has` needle.
#[tokio::test]
async fn test_float_sign_is_ignored_in_column_comparisons_and_array_has() {
    let nan = f64::NAN;
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..10)) as ArrayRef,
        ),
        (
            "a",
            Arc::new(Float64Array::from(vec![
                Some(-nan),
                Some(nan),
                Some(-0.0),
                Some(0.0),
                Some(1.0),
                Some(-1.0),
                Some(1.0),
                None,
                Some(0.0),
                Some(-nan),
            ])) as ArrayRef,
        ),
        (
            "b",
            Arc::new(Float64Array::from(vec![
                Some(nan),
                Some(-nan),
                Some(0.0),
                Some(-0.0),
                Some(1.0),
                Some(1.0),
                Some(-1.0),
                Some(0.0),
                None,
                Some(0.0),
            ])) as ArrayRef,
        ),
        (
            "l",
            Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>(vec![
                Some(vec![Some(-nan)]),
                Some(vec![Some(nan)]),
                Some(vec![Some(-0.0)]),
                Some(vec![Some(0.0)]),
                Some(vec![Some(1.0)]),
                Some(vec![None, Some(-0.0)]),
                Some(vec![None]),
                Some(vec![]),
                None,
                Some(vec![Some(1.0)]),
            ])) as ArrayRef,
        ),
    ])
    .unwrap();

    DatasetTestCases::from_data(batch)
        .with_index_types("l", [None, Some(IndexType::LabelList)])
        .run(|ds: Dataset, _original: RecordBatch| async move {
            assert_filter_ids(&ds, "a = b", &[0, 1, 2, 3, 4]).await;
            assert_filter_ids(&ds, "a != b", &[5, 6, 9]).await;
            assert_filter_ids(&ds, "a < b", &[5]).await;
            assert_filter_ids(&ds, "a <= b", &[0, 1, 2, 3, 4, 5]).await;
            assert_filter_ids(&ds, "a > b", &[6, 9]).await;
            assert_filter_ids(&ds, "a >= b", &[0, 1, 2, 3, 4, 6, 9]).await;
            for zero in ["0.0", "-0.0"] {
                assert_filter_ids(&ds, &format!("array_has(l, {zero})"), &[2, 3, 5]).await;
            }
            for nan in ["CAST('NaN' AS DOUBLE)", "-CAST('NaN' AS DOUBLE)"] {
                assert_filter_ids(&ds, &format!("array_has(l, {nan})"), &[0, 1]).await;
            }
        })
        .await;
}

/// A rewritten zero predicate still has to reach a scalar index. Without this,
/// the rewrite could reshape the predicate into something `maybe_indexed_column`
/// no longer recognizes, and every zero filter would quietly fall back to a full
/// scan plus refine while still returning the right rows. Only the default BTree
/// index is covered here; the other index types are exercised for row equality by
/// `test_query_float_special_values`, not for pushdown.
#[tokio::test]
async fn test_float_zero_predicate_uses_scalar_index() {
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..4)) as ArrayRef,
        ),
        (
            "value",
            Arc::new(Float64Array::from(vec![0.0, -0.0, 1.0, -1.0])) as ArrayRef,
        ),
    ])
    .unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut ds = Dataset::write(reader, "memory://zero_index_pushdown", None)
        .await
        .unwrap();
    ds.create_index(
        &["value"],
        IndexType::Scalar,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    for predicate in [
        "value = 0.0",
        "value < 0.0",
        "value > 0.0",
        "value != 0.0",
        "value BETWEEN -1.0 AND 0.0",
        "value > 0.0 AND value < 1.0",
    ] {
        let plan = ds
            .scan()
            .filter(predicate)
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            plan.contains("ScalarIndexQuery"),
            "`{predicate}` should use the scalar index, got plan:\n{plan}"
        );
        // The rewrite's output survives a second `optimize_expr`, which the scan
        // path does run, so each required range must appear exactly once. `>` has
        // two disjoint ranges: ordinary values above zero and negative NaNs below
        // negative infinity. A two-sided bound needs neither NaN range, so it
        // stays one range.
        let expected_searches = if predicate == "value > 0.0" { 2 } else { 1 };
        assert_eq!(
            plan.matches("value_idx").count(),
            expected_searches,
            "`{predicate}` should search each required range once, got plan:\n{plan}"
        );
    }

    // Rows appended after the index is built are answered by the unindexed scan
    // while the rest come from the index. Both halves have to agree.
    let appended = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from_iter_values(4..8)) as ArrayRef,
        ),
        (
            "value",
            Arc::new(Float64Array::from(vec![0.0, -0.0, 1.0, -1.0])) as ArrayRef,
        ),
    ])
    .unwrap();
    let ds = InsertBuilder::new(Arc::new(ds))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![appended])
        .await
        .unwrap();

    assert_filter_ids_with_and_without_index(&ds, "value = 0.0", &[0, 1, 4, 5]).await;
    assert_filter_ids_with_and_without_index(&ds, "value < 0.0", &[3, 7]).await;
    assert_filter_ids_with_and_without_index(&ds, "value >= 0.0", &[0, 1, 2, 4, 5, 6]).await;
}

#[tokio::test]
#[rstest::rstest]
#[case::date32(DataType::Date32, 0)]
#[case::date64(DataType::Date64, 1)]
async fn test_query_date(#[case] data_type: DataType, #[case] shard: usize) {
    let batch = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", array::rand_type(&data_type).with_random_nulls(0.1))
        .into_batch_rows(RowCount::from(60))
        .unwrap();

    DatasetTestCases::from_data(batch)
        .with_shard(shard, 2)
        .with_index_types(
            "value",
            [
                None,
                Some(IndexType::Bitmap),
                Some(IndexType::BTree),
                Some(IndexType::BloomFilter),
                Some(IndexType::ZoneMap),
            ],
        )
        .run(|ds: Dataset, original: RecordBatch| async move {
            test_scan(&original, &ds).await;
            test_take(&original, &ds).await;
            test_filter(&original, &ds, "value < current_date()").await;
            // Mid-range literal: rand_type samples dates from the fixed range
            // [2023-01-01, 2024-01-01), so this splits the generated values
            test_filter(&original, &ds, "value > DATE '2023-07-01'").await;
            test_filter(&original, &ds, "value is null").await;
            test_filter(&original, &ds, "value is not null").await;
        })
        .await
}

#[tokio::test]
#[rstest::rstest]
#[case::timestamp_second(DataType::Timestamp(TimeUnit::Second, None), 0)]
#[case::timestamp_millisecond(DataType::Timestamp(TimeUnit::Millisecond, None), 1)]
#[case::timestamp_microsecond(DataType::Timestamp(TimeUnit::Microsecond, None), 2)]
#[case::timestamp_nanosecond(DataType::Timestamp(TimeUnit::Nanosecond, None), 3)]
async fn test_query_timestamp(#[case] data_type: DataType, #[case] shard: usize) {
    let batch = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", array::rand_type(&data_type).with_random_nulls(0.1))
        .into_batch_rows(RowCount::from(60))
        .unwrap();

    DatasetTestCases::from_data(batch)
        .with_shard(shard, 4)
        .with_index_types(
            "value",
            [
                None,
                Some(IndexType::BTree),
                Some(IndexType::Bitmap),
                Some(IndexType::BloomFilter),
                Some(IndexType::ZoneMap),
            ],
        )
        .run(|ds: Dataset, original: RecordBatch| async move {
            test_scan(&original, &ds).await;
            test_take(&original, &ds).await;
            test_filter(&original, &ds, "value < current_timestamp()").await;
            // Mid-range literal: rand_type samples timestamps from the fixed range
            // [2023-01-01, 2024-01-01), so this splits the generated values
            test_filter(&original, &ds, "value > TIMESTAMP '2023-07-01 00:00:00'").await;
            test_filter(&original, &ds, "value is null").await;
            test_filter(&original, &ds, "value is not null").await;
        })
        .await
}

#[tokio::test]
#[rstest::rstest]
#[case::utf8(DataType::Utf8, 0)]
#[case::large_utf8(DataType::LargeUtf8, 1)]
// #[case::string_view(DataType::Utf8View)] // TODO: https://github.com/lancedb/lance/issues/5172
async fn test_query_string(#[case] data_type: DataType, #[case] shard: usize) {
    // Create arrays that include empty strings
    let string_values = vec![
        Some("hello"),
        Some("world"),
        Some(""),
        Some("test"),
        Some("data"),
        Some(""),
        None,
        Some("apple"),
        Some("zebra"),
        Some(""),
    ];

    let value_array: ArrayRef = match data_type {
        DataType::Utf8 => Arc::new(StringArray::from(string_values.clone())),
        DataType::LargeUtf8 => Arc::new(LargeStringArray::from(string_values.clone())),
        DataType::Utf8View => Arc::new(StringViewArray::from(string_values.clone())),
        _ => unreachable!(),
    };

    let id_array = Arc::new(Int32Array::from((0..10).collect::<Vec<i32>>()));

    let batch =
        RecordBatch::try_from_iter(vec![("id", id_array as ArrayRef), ("value", value_array)])
            .unwrap();

    DatasetTestCases::from_data(batch)
        .with_shard(shard, 2)
        .with_index_types(
            "value",
            [
                None,
                Some(IndexType::Bitmap),
                Some(IndexType::BTree),
                Some(IndexType::BloomFilter),
                Some(IndexType::ZoneMap),
            ],
        )
        .run(|ds: Dataset, original: RecordBatch| async move {
            test_scan(&original, &ds).await;
            test_take(&original, &ds).await;
            test_filter(&original, &ds, "value = 'hello'").await;
            test_filter(&original, &ds, "value != 'hello'").await;
            test_filter(&original, &ds, "value IS DISTINCT FROM 'hello'").await;
            test_filter(&original, &ds, "value IS NOT DISTINCT FROM 'hello'").await;
            test_filter(&original, &ds, "value = ''").await;
            test_filter(&original, &ds, "value > 'hello'").await;
            test_filter(&original, &ds, "value is null").await;
            test_filter(&original, &ds, "value is not null").await;
        })
        .await
}

#[tokio::test]
#[rstest::rstest]
#[case::binary(DataType::Binary, 0)]
#[case::large_binary(DataType::LargeBinary, 1)]
// #[case::binary_view(DataType::BinaryView)] // TODO: https://github.com/lancedb/lance/issues/5172
async fn test_query_binary(#[case] data_type: DataType, #[case] shard: usize) {
    // Create arrays that include empty binary
    let binary_values = vec![
        Some(b"hello".as_slice()),
        Some(b"world".as_slice()),
        Some(b"".as_slice()),
        Some(b"test".as_slice()),
        Some(b"data".as_slice()),
        Some(b"".as_slice()),
        None,
        Some(b"apple".as_slice()),
        Some(b"zebra".as_slice()),
        Some(b"".as_slice()),
    ];

    let value_array: ArrayRef = match data_type {
        DataType::Binary => Arc::new(BinaryArray::from(binary_values.clone())),
        DataType::LargeBinary => Arc::new(LargeBinaryArray::from(binary_values.clone())),
        DataType::BinaryView => Arc::new(BinaryViewArray::from(binary_values.clone())),
        _ => unreachable!(),
    };

    let id_array = Arc::new(Int32Array::from((0..10).collect::<Vec<i32>>()));

    let batch =
        RecordBatch::try_from_iter(vec![("id", id_array as ArrayRef), ("value", value_array)])
            .unwrap();

    DatasetTestCases::from_data(batch)
        .with_shard(shard, 2)
        .with_index_types(
            "value",
            [
                None,
                Some(IndexType::Bitmap),
                Some(IndexType::BTree),
                Some(IndexType::BloomFilter),
                Some(IndexType::ZoneMap),
            ],
        )
        .run(|ds: Dataset, original: RecordBatch| async move {
            test_scan(&original, &ds).await;
            test_take(&original, &ds).await;
            test_filter(&original, &ds, "value = X'68656C6C6F'").await; // 'hello' in hex
            test_filter(&original, &ds, "value != X'68656C6C6F'").await;
            test_filter(&original, &ds, "value is null").await;
            test_filter(&original, &ds, "value is not null").await;
        })
        .await
}

#[tokio::test]
#[rstest::rstest]
// TODO: Add Decimal32 and Decimal64 https://github.com/lancedb/lance/issues/5174
#[case::decimal128(DataType::Decimal128(38, 10), 0)]
#[case::decimal256(DataType::Decimal256(76, 20), 1)]
async fn test_query_decimal(#[case] data_type: DataType, #[case] shard: usize) {
    let batch = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", array::rand_type(&data_type).with_random_nulls(0.1))
        .into_batch_rows(RowCount::from(60))
        .unwrap();

    DatasetTestCases::from_data(batch)
        .with_shard(shard, 2)
        .with_index_types(
            "value",
            // NOTE: BloomFilter not supported for decimals
            [None, Some(IndexType::Bitmap), Some(IndexType::BTree)],
        )
        .run(|ds: Dataset, original: RecordBatch| async move {
            test_scan(&original, &ds).await;
            test_take(&original, &ds).await;
            test_filter(&original, &ds, "value > 0").await;
            test_filter(&original, &ds, "value < 0").await;
            test_filter(&original, &ds, "value is null").await;
            test_filter(&original, &ds, "value is not null").await;
        })
        .await
}

/// Regression test: filtered scan panics after compaction with SRID when a
/// RangeWithBitmap segment appears after a Range segment in a fragment's
/// RowIdSequence. The bitmap iterator was advanced using a global offset
/// instead of a range-local position, exhausting the iterator.
///
/// Sequence: Write(2 frags) → Delete(from frag1) → Compact → CreateIndex → FilteredScan
#[tokio::test]
async fn test_filtered_scan_after_compact_with_srid() {
    use arrow::record_batch::RecordBatchIterator;

    // Write 100 rows across 2 fragments (50 each) with stable row IDs.
    let batch = RecordBatch::try_from_iter(vec![(
        "int_col",
        Arc::new(Int32Array::from_iter_values(0..100)) as ArrayRef,
    )])
    .unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let write_params = WriteParams {
        enable_stable_row_ids: true,
        max_rows_per_file: 50,
        ..Default::default()
    };
    let mut ds = Dataset::write(reader, "memory://compact_srid_test", Some(write_params))
        .await
        .unwrap();
    assert_eq!(ds.get_fragments().len(), 2);
    assert_eq!(ds.count_rows(None).await.unwrap(), 100);

    // Delete some rows from the second fragment to create holes.
    // After compaction, this fragment's row_ids become a RangeWithBitmap segment.
    ds.delete("int_col >= 60 AND int_col < 70").await.unwrap();
    assert_eq!(ds.count_rows(None).await.unwrap(), 90);

    // Compact: merges both fragments into one. The output RowIdSequence has
    // multiple segments: Range(0..50) followed by RangeWithBitmap(50..100).
    // The RangeWithBitmap segment has offset_start=50 from the preceding Range.
    compact_files(&mut ds, CompactionOptions::default(), None)
        .await
        .unwrap();

    // Create a BTree index so filtered scans use mask_to_offset_ranges.
    ds.create_index(
        &["int_col"],
        IndexType::BTree,
        None,
        &lance_index::scalar::ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();

    // Filtered scan: the index produces a RowAddrMask, which is passed to
    // mask_to_offset_ranges on the multi-segment RowIdSequence. Before the
    // fix, this panicked with "called Option::unwrap() on a None value".
    let results = ds
        .scan()
        .filter("int_col < 200")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(
        results.num_rows(),
        90,
        "Expected 90 rows (100 written - 10 deleted) but got {}",
        results.num_rows()
    );
}

/// Verifies that a zone map index on a string column is used (ScalarIndexQuery
/// in the plan) for both IS NULL and IS NOT NULL predicate filters.
///
/// IS NOT NULL must not silently fall back to a full scan when a zone map
/// index exists — both predicates should leverage the index.
#[tokio::test]
async fn test_zone_map_null_index_used() {
    // 6 non-null strings and 4 null values across 10 rows.
    let string_values = vec![
        Some("alpha"),
        None,
        Some("beta"),
        Some("gamma"),
        None,
        Some("delta"),
        None,
        Some("epsilon"),
        Some("zeta"),
        None,
    ];
    let value_array = Arc::new(StringArray::from(string_values)) as ArrayRef;
    let id_array = Arc::new(Int32Array::from((0..10).collect::<Vec<i32>>())) as ArrayRef;
    let batch = RecordBatch::try_from_iter(vec![("id", id_array), ("value", value_array)]).unwrap();

    let mut ds = InsertBuilder::new("memory://")
        .execute(vec![batch])
        .await
        .unwrap();

    ds.create_index(
        &["value"],
        IndexType::ZoneMap,
        None,
        &lance_index::scalar::ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();

    // IS NULL: the zone map index must appear in the plan.
    let plan = ds
        .scan()
        .filter("value IS NULL")
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(
        plan.contains("ScalarIndexQuery"),
        "IS NULL should use zone map index, got plan:\n{}",
        plan
    );
    let null_batch = ds
        .scan()
        .filter("value IS NULL")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(null_batch.num_rows(), 4);

    // IS NOT NULL: the zone map index must also appear in the plan.
    let plan = ds
        .scan()
        .filter("value IS NOT NULL")
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(
        plan.contains("ScalarIndexQuery"),
        "IS NOT NULL should use zone map index, got plan:\n{}",
        plan
    );
    let non_null_batch = ds
        .scan()
        .filter("value IS NOT NULL")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(non_null_batch.num_rows(), 6);
}
