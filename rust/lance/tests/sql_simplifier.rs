// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int32Type, Int64Type};
use arrow_array::{
    ArrayRef, Decimal128Array, Int32Array, Int64Array, RecordBatch, RecordBatchIterator,
    TimestampMillisecondArray, TimestampSecondArray,
};
use lance::Dataset;

async fn test_dataset(uri: &str) -> Dataset {
    let t0 = 1_735_689_600;
    let ts = [Some(t0), Some(t0 + 1), Some(t0 + 2), Some(0), None];
    let big = [Some(1), Some(2), Some(5), Some(1_i64 << 40), None];
    let ts_ms: Vec<_> = ts.iter().map(|v| v.map(|s| s * 1_000)).collect();
    let d = Decimal128Array::from(vec![Some(0), Some(100), Some(150), Some(199), None])
        .with_precision_and_scale(10, 2)
        .unwrap();
    let i32a = |v: [Option<i32>; 5]| -> ArrayRef { Arc::new(Int32Array::from(v.to_vec())) };
    let id: ArrayRef = Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4]));
    let ts_s: ArrayRef = Arc::new(TimestampSecondArray::from(ts.to_vec()).with_timezone("UTC"));
    let batch = RecordBatch::try_from_iter([
        ("id", id),
        ("ts_s", ts_s),
        ("ts_ms", Arc::new(TimestampMillisecondArray::from(ts_ms))),
        ("d", Arc::new(d)),
        ("big", Arc::new(Int64Array::from(big.to_vec()))),
        ("x", i32a([Some(1), Some(2), Some(3), Some(5), None])),
        ("a", i32a([Some(1), Some(2), Some(9), Some(5), None])),
        ("b", i32a([Some(1), Some(8), Some(3), Some(5), None])),
    ])
    .unwrap();
    let schema = batch.schema();
    Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
        .await
        .unwrap()
}

async fn try_ids(ds: &Dataset, sql: &str, rhs: Option<&[i32]>) -> lance_core::Result<Vec<i32>> {
    let mut b = ds.sql(sql);
    if let Some(ids) = rhs {
        let arr = Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef;
        b = b.register_arrow(
            "rhs",
            vec![RecordBatch::try_from_iter([("id", arr)]).unwrap()],
        )?;
    }
    let out = b.build().await?.into_batch_records().await?;
    Ok(out
        .iter()
        .flat_map(|x| x.column(0).as_primitive::<Int32Type>().values().iter())
        .copied()
        .collect())
}

async fn ids(ds: &Dataset, sql: &str) -> Vec<i32> {
    try_ids(ds, sql, None).await.unwrap()
}

async fn col_i64(ds: &Dataset, sql: &str, col: usize) -> Vec<i64> {
    let out = ds.sql(sql).build().await.unwrap();
    let batches = out.into_batch_records().await.unwrap();
    batches
        .iter()
        .flat_map(|x| x.column(col).as_primitive::<Int64Type>().values().iter())
        .copied()
        .collect()
}

#[tokio::test]
async fn test_sql_preserves_finer_unit_timestamps() {
    let ds = test_dataset("memory://sqlwire_ts").await;
    let t = "TIMESTAMP '2025-01-01T00:00:01.5Z'";
    let q_ms = "SELECT id FROM dataset WHERE ts_ms = TIMESTAMP '2025-01-01 00:00:01.0005'";
    let q_having = format!("SELECT id FROM dataset GROUP BY id, ts_s HAVING ts_s = {t}");
    let q_case = format!("SELECT CASE WHEN ts_s = {t} THEN 1 ELSE 0 END FROM dataset ORDER BY id");
    let q_cnt = format!("SELECT COUNT(*) FROM dataset WHERE ts_s < {t}");
    let q_join = format!("SELECT d.id FROM dataset d JOIN rhs r ON d.id = r.id AND d.ts_s = {t}");
    assert!(ids(&ds, q_ms).await.is_empty());
    assert!(ids(&ds, &q_having).await.is_empty());
    assert_eq!(col_i64(&ds, &q_case, 0).await, [0; 5]);
    assert_eq!(col_i64(&ds, &q_cnt, 0).await, [3]);
    let joined = try_ids(&ds, &q_join, Some(&[0, 1, 2, 3, 4])).await.unwrap();
    assert!(joined.is_empty());
    let q_ts_sc =
        "SELECT id FROM dataset WHERE false AND ts_s < CAST(COALESCE('abc', 'x') AS TIMESTAMP)";
    assert!(ids(&ds, q_ts_sc).await.is_empty());
}

#[tokio::test]
async fn test_sql_preserves_value_changing_casts() {
    let ds = test_dataset("memory://sqlwire_cast").await;
    let q_pct = "SELECT percentile_cont(0.0) WITHIN GROUP (ORDER BY x), percentile_cont(1.0) WITHIN GROUP (ORDER BY x) FROM dataset";
    let b = ds.sql(q_pct).build().await.unwrap();
    let pct = b.into_batch_records().await.unwrap();
    let row = pct.iter().find(|r| r.num_rows() > 0).unwrap();
    assert_eq!(row.column(0).as_primitive::<Float64Type>().value(0), 1.0);
    assert_eq!(row.column(1).as_primitive::<Float64Type>().value(0), 5.0);
    let q_cast = "SELECT id FROM dataset WHERE CAST(d AS INT) = 1 ORDER BY id";
    let q_try = "SELECT id FROM dataset WHERE TRY_CAST(big AS INT) != 5 ORDER BY id";
    let q_semi = "SELECT id FROM (SELECT CAST(id + 1 AS INT) AS id, d FROM dataset) WHERE CAST(d AS INT) IN (SELECT id FROM rhs) ORDER BY id";
    let q_sc = "SELECT id FROM dataset WHERE false AND CAST(big + CAST(COALESCE('abc', 'x') AS BIGINT) AS INT) = 1";
    let q_err = "SELECT id FROM dataset WHERE CAST(big AS INT) != 5";
    assert_eq!(ids(&ds, q_cast).await, [1, 2, 3]);
    assert_eq!(ids(&ds, q_try).await, [0, 1]);
    assert_eq!(try_ids(&ds, q_semi, Some(&[1])).await.unwrap(), [2, 3, 4]);
    assert!(ids(&ds, q_sc).await.is_empty());
    let m = try_ids(&ds, q_err, None)
        .await
        .unwrap_err()
        .to_string()
        .to_ascii_lowercase();
    assert!(
        m.contains("can't cast value 1099511627776 to type int32")
            && !m.contains("stands for a cast"),
        "{m}"
    );
    let q_sc_err =
        "SELECT id FROM dataset WHERE CAST(big + CAST(COALESCE('abc', 'x') AS BIGINT) AS INT) = 1";
    let sc_err = try_ids(&ds, q_sc_err, None)
        .await
        .unwrap_err()
        .to_string()
        .to_ascii_lowercase();
    assert!(
        sc_err.contains("cannot cast string 'abc' to value of int64 type")
            && !sc_err.contains("should have been simplified"),
        "{sc_err}"
    );
    let mut scan_err = ds.scan();
    scan_err
        .filter("CAST(big + CAST(COALESCE('abc', 'x') AS BIGINT) AS INT) = 1")
        .unwrap();
    let err_msg = scan_err
        .try_into_batch()
        .await
        .unwrap_err()
        .to_string()
        .to_ascii_lowercase();
    assert!(
        err_msg.contains("cannot cast string 'abc' to value of int64 type")
            && !err_msg.contains("should have been simplified"),
        "{err_msg}"
    );
    let q_sum = "SELECT SUM(big + 1), SUM(big + 2) FROM dataset";
    assert_eq!(col_i64(&ds, q_sum, 0).await, [(1_i64 << 40) + 12]);
    assert_eq!(col_i64(&ds, q_sum, 1).await, [(1_i64 << 40) + 16]);
    let explain = ds
        .sql(&format!("EXPLAIN {q_sum}"))
        .build()
        .await
        .unwrap()
        .into_batch_records()
        .await
        .unwrap();
    let logical_plan = explain
        .iter()
        .flat_map(|batch| {
            let keys = batch.column(0).as_string::<i32>();
            let vals = batch.column(1).as_string::<i32>();
            (0..batch.num_rows())
                .filter(|&i| keys.value(i) == "logical_plan")
                .map(|i| vals.value(i).to_string())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        logical_plan.contains("count(dataset.big)"),
        "{logical_plan}"
    );
}

#[tokio::test]
async fn test_sql_preserves_combined_in_lists() {
    let ds = test_dataset("memory://sqlwire_in").await;
    let q_or = "SELECT id FROM dataset WHERE x NOT IN (1, 2) OR x NOT IN (3, 4) ORDER BY id";
    let q_and = "SELECT id FROM dataset WHERE x IN (a) AND x IN (b) ORDER BY id";
    assert_eq!(ids(&ds, q_or).await, [0, 1, 2, 3]);
    assert_eq!(ids(&ds, q_and).await, [0, 3]);
    let q_in_sc = "SELECT id FROM dataset WHERE false AND big IN (1, 2) AND big IN (3, CAST(COALESCE('abc', 'x') AS BIGINT))";
    assert!(ids(&ds, q_in_sc).await.is_empty());
}

#[tokio::test]
async fn test_sql_joins_filter_the_right_column() {
    let ds = test_dataset("memory://sqlwire_join_filters").await;
    let max_id = "(SELECT max(id) AS m FROM dataset WHERE x = 5)";
    let max_x = "(SELECT max(x) AS m FROM dataset WHERE id = 2)";

    // Both sides of the first join have an `id`.
    let q_same_name = format!(
        "SELECT a.id FROM dataset a JOIN dataset b ON a.x % 2 = b.x % 2 \
         JOIN {max_id} k ON b.id = k.m ORDER BY a.id"
    );
    assert_eq!(ids(&ds, &q_same_name).await, [0, 2, 3]);

    // The semi join key is `b` on one side and `id` on the other.
    let q_semi = format!(
        "SELECT s.b FROM (SELECT * FROM dataset p WHERE p.b IN \
         (SELECT q.id FROM dataset q WHERE q.b <> p.a)) s JOIN {max_x} k ON s.b = k.m"
    );
    assert_eq!(ids(&ds, &q_semi).await, [3]);
}
