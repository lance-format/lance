// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::types::Float32Type;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch,
    RecordBatchIterator, UInt8Array, cast::AsArray,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Schema};
use datafusion::physical_plan::{ExecutionPlan, collect};
use lance_core::ROW_ID;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_index::vector::DIST_COL;
use lance_index::vector::bq::RQBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_linalg::distance::DistanceType;

use super::direct_take::DIRECT_TAKE_ROWS_METRIC;
use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::{ReadParams, WriteMode, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;
use crate::session::{RequestPlannerConfig, Session};

fn sum_metric_by_name(plan: &Arc<dyn ExecutionPlan>, metric_name: &str) -> usize {
    let mut total = 0usize;
    if let Some(metrics) = plan.metrics() {
        for m in metrics.iter() {
            if m.value().name() == metric_name {
                total += m.value().as_usize();
            }
        }
    }
    for child in plan.children() {
        total += sum_metric_by_name(child, metric_name);
    }
    total
}

fn make_f32_batch(
    start_id: i32,
    num_rows: usize,
    dim: usize,
    tenant_fn: impl Fn(usize) -> i32,
    inject_bad_vectors: bool,
) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tenant", DataType::Int32, false),
        Field::new("tag", DataType::Int32, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            true,
        ),
    ]));

    let mut ids = Vec::with_capacity(num_rows);
    let mut tenants = Vec::with_capacity(num_rows);
    let mut tags = Vec::with_capacity(num_rows);
    let mut raw_vals: Vec<Option<f32>> = Vec::with_capacity(num_rows * dim);
    let mut outer_valid: Vec<bool> = Vec::with_capacity(num_rows);

    for i in 0..num_rows {
        let id = start_id + i as i32;
        ids.push(id);
        let t = tenant_fn(i);
        tenants.push(t);
        tags.push(id % 7);

        let is_outer_null = inject_bad_vectors && i == 0;
        let is_inner_null = inject_bad_vectors && i == 1;
        let is_nan = inject_bad_vectors && i == 2;
        let is_inf = inject_bad_vectors && i == 3;
        outer_valid.push(!is_outer_null);

        for d in 0..dim {
            let base = (((id as u32).wrapping_mul(2654435761) ^ (d as u32 * 31)) % 997) as f32
                / 498.5
                - 1.0;
            if is_inner_null && d == 0 {
                raw_vals.push(None);
            } else if is_nan && d == 0 {
                raw_vals.push(Some(f32::NAN));
            } else if is_inf && d == 0 {
                raw_vals.push(Some(f32::INFINITY));
            } else {
                raw_vals.push(Some(base));
            }
        }
    }

    let values = Arc::new(Float32Array::from(raw_vals)) as ArrayRef;
    let field = Arc::new(Field::new("item", DataType::Float32, true));
    let nulls = if inject_bad_vectors {
        Some(NullBuffer::from(outer_valid))
    } else {
        None
    };
    let vec_arr = FixedSizeListArray::try_new(field, dim as i32, values, nulls).unwrap();

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(Int32Array::from(tenants)),
            Arc::new(Int32Array::from(tags)),
            Arc::new(vec_arr),
        ],
    )
    .unwrap()
}

async fn run_ann_and_flat_parity(
    ds: &Arc<Dataset>,
    query_vec: &Float32Array,
    filter: &str,
    k: usize,
    metric: DistanceType,
    distance_range: Option<(Option<f32>, Option<f32>)>,
    refine_factor: Option<u32>,
) -> (Vec<(u64, f32)>, Vec<(u64, f32)>, usize, usize) {
    let mut ann_scan = ds.scan();
    ann_scan
        .with_row_id()
        .project(&["id"])
        .unwrap()
        .filter(filter)
        .unwrap()
        .prefilter(true)
        .nearest("vec", query_vec, k)
        .unwrap()
        .distance_metric(metric);
    if let Some((lb, ub)) = distance_range {
        ann_scan.distance_range(lb, ub);
    }
    if let Some(rf) = refine_factor {
        ann_scan.refine(rf);
    }
    let ann_plan = ann_scan.create_plan().await.unwrap();
    let ann_batches = collect(
        ann_plan.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    let direct_rows = sum_metric_by_name(&ann_plan, DIRECT_TAKE_ROWS_METRIC);
    let parts_searched = sum_metric_by_name(&ann_plan, "partitions_searched");

    let mut ann_out = Vec::new();
    for b in ann_batches {
        let rids = b
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<arrow::datatypes::UInt64Type>();
        let dists = b
            .column_by_name(DIST_COL)
            .unwrap()
            .as_primitive::<Float32Type>();
        for i in 0..b.num_rows() {
            ann_out.push((rids.value(i), dists.value(i)));
        }
    }

    let mut flat_scan = ds.scan();
    flat_scan
        .with_row_id()
        .project(&["id"])
        .unwrap()
        .filter(filter)
        .unwrap()
        .prefilter(true)
        .nearest("vec", query_vec, k)
        .unwrap()
        .distance_metric(metric)
        .use_index(false);
    if let Some((lb, ub)) = distance_range {
        flat_scan.distance_range(lb, ub);
    }
    let flat_batches: Vec<RecordBatch> = flat_scan.try_into_batch().await.map(|b| vec![b]).unwrap();
    let mut flat_out = Vec::new();
    for b in flat_batches {
        let rids = b
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<arrow::datatypes::UInt64Type>();
        let dists = b
            .column_by_name(DIST_COL)
            .unwrap()
            .as_primitive::<Float32Type>();
        for i in 0..b.num_rows() {
            if dists.is_valid(i) && dists.value(i).is_finite() {
                flat_out.push((rids.value(i), dists.value(i)));
            }
        }
    }

    (ann_out, flat_out, direct_rows, parts_searched)
}

#[tokio::test]
async fn test_direct_take_fires_on_clustered_cold_and_matches_flat_with_bad_vectors_and_bounds() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 32usize;

    // 4 fragments × 512 rows = 2,048 rows.
    // Fragment 0 has clustered tenant == 42 on rows 0..24 (with rows 0..4 containing outer null,
    // inner child null, NaN, and Inf to prove KeepFiniteVectors bit-for-bit parity!).
    let b0 = make_f32_batch(
        0,
        512,
        dim,
        |i| if i < 24 { 42 } else { 100 + (i as i32 % 50) },
        true,
    );
    let schema = b0.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b0)], schema.clone()),
        uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    for f in 1..4 {
        let bf = make_f32_batch(f * 512, 512, dim, |i| 200 + (i as i32 % 50), false);
        ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(bf)], schema.clone()),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }

    // Build BTree scalar index on `tenant` and IVF_RQ (nlist=64 -> AutoProbePolicy guaranteed
    // Wave-1 min_probes >= 24 > 2 * take_cost(7)) on `vec` with Cosine metric.
    ds.create_index(
        &["tenant"],
        IndexType::BTree,
        Some("tenant_btree".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let ivf_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(128),
        RQBuildParams::new(5),
    );
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &ivf_params,
        true,
    )
    .await
    .unwrap();

    // Delete 2 live rows inside tenant == 42 to test deletion-vector interaction.
    ds.delete("id IN (5, 6)").await.unwrap();

    // Append an unindexed tail fragment with 2 more tenant == 42 rows to test knn_combined!
    let tail = make_f32_batch(4 * 512, 64, dim, |i| if i < 2 { 42 } else { 999 }, false);
    let _ = Dataset::write(
        RecordBatchIterator::new(vec![Ok(tail)], schema.clone()),
        uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Cold session (index_cache = 0) -> O6A MUST fire on clustered tenant == 42.
    let cold_session = Arc::new(Session::new(0, 0, Default::default()));
    let cold_ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(cold_session),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );

    let q_vals: Vec<f32> = (0..dim).map(|d| (d as f32 + 1.0) / dim as f32).collect();
    let q_arr = Float32Array::from(q_vals);

    // 1. Exact top-120 parity vs flat (k=120 guarantees Cosine AutoProbePolicy min_probes >= 18 > 14
    // deterministically regardless of k-means seed, while testing bad vectors, deletions,
    // unindexed tail, and Cosine 2.0/0.5 scaling!).
    let (ann, flat, direct_rows, parts) = run_ann_and_flat_parity(
        &cold_ds,
        &q_arr,
        "tenant = 42",
        120,
        DistanceType::Cosine,
        None,
        None,
    )
    .await;
    assert_eq!(direct_rows, 22, "24 indexed rows minus 2 deleted rows");
    assert_eq!(parts, 0, "direct take must issue 0 IVF partition searches");
    // Row 0 = outer null, row 1 = inner child null, row 2 = NaN, row 3 = Inf.
    // `KeepFiniteVectors` excludes all 4 (while raw flat KNN admits inner child null row 1).
    for bad_row in [0u64, 1, 2, 3] {
        assert!(
            !ann.iter().any(|(r, _)| *r == bad_row),
            "direct take must exclude bad vector row {bad_row} matching KeepFiniteVectors"
        );
    }
    let flat_finite: Vec<(u64, f32)> = flat.into_iter().filter(|(r, _)| *r != 1).collect();
    assert_eq!(ann.len(), 20, "18 finite indexed + 2 unindexed tail rows");
    assert_eq!(ann.len(), flat_finite.len());
    for ((ar, ad), (fr, fd)) in ann.iter().zip(flat_finite.iter()) {
        assert_eq!(ar, fr, "row id mismatch vs exact flat oracle");
        assert!(
            (ad - fd).abs() < 1e-4,
            "Cosine distance scale mismatch: ann={ad} vs flat={fd}"
        );
    }

    // 2. Distance range [lower_bound, upper_bound) parity on quantized Cosine scale!
    let lb = flat_finite[2].1;
    let ub = flat_finite[7].1;
    let (ann_r, flat_r, direct_rows_r, parts_r) = run_ann_and_flat_parity(
        &cold_ds,
        &q_arr,
        "tenant = 42",
        120,
        DistanceType::Cosine,
        Some((Some(lb), Some(ub))),
        None,
    )
    .await;
    assert_eq!(direct_rows_r, 22);
    assert_eq!(parts_r, 0);
    let flat_r_finite: Vec<(u64, f32)> = flat_r.into_iter().filter(|(r, _)| *r != 1).collect();
    assert_eq!(
        ann_r.iter().map(|(r, _)| *r).collect::<Vec<_>>(),
        flat_r_finite.iter().map(|(r, _)| *r).collect::<Vec<_>>(),
        "distance_range [lb, ub) must match flat oracle exactly"
    );

    // 3. Explicit caller overrides MUST bypass O6A (`direct_take_rows == 0`)!
    // 3a. quantized_refine
    let mut qr_scan = cold_ds.scan();
    qr_scan
        .filter("tenant = 42")
        .unwrap()
        .prefilter(true)
        .nearest("vec", &q_arr, 10)
        .unwrap()
        .distance_metric(DistanceType::Cosine)
        .quantized_refine(2);
    let qr_plan = qr_scan.create_plan().await.unwrap();
    let _ = collect(
        qr_plan.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    assert_eq!(sum_metric_by_name(&qr_plan, DIRECT_TAKE_ROWS_METRIC), 0);

    // 3b. Explicit fixed nprobes
    let mut np_scan = cold_ds.scan();
    np_scan
        .filter("tenant = 42")
        .unwrap()
        .prefilter(true)
        .nearest("vec", &q_arr, 10)
        .unwrap()
        .distance_metric(DistanceType::Cosine)
        .nprobes(4);
    let np_plan = np_scan.create_plan().await.unwrap();
    let _ = collect(
        np_plan.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    assert_eq!(sum_metric_by_name(&np_plan, DIRECT_TAKE_ROWS_METRIC), 0);

    // 3c. Explicit search_effort != 0.5
    let mut se_scan = cold_ds.scan();
    se_scan
        .filter("tenant = 42")
        .unwrap()
        .prefilter(true)
        .nearest("vec", &q_arr, 10)
        .unwrap()
        .distance_metric(DistanceType::Cosine)
        .search_effort(0.8)
        .unwrap();
    let se_plan = se_scan.create_plan().await.unwrap();
    let _ = collect(
        se_plan.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    assert_eq!(sum_metric_by_name(&se_plan, DIRECT_TAKE_ROWS_METRIC), 0);

    // 4. Warm-IVF cache MUST decline O6A (`direct_take_rows == 0`) so warm-IVF never regresses!
    let warm_session = Arc::new(Session::default());
    let warm_ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(warm_session),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    warm_ds.prewarm_index("vec_idx").await.unwrap();
    let mut w_scan = warm_ds.scan();
    w_scan
        .filter("tenant = 42")
        .unwrap()
        .prefilter(true)
        .nearest("vec", &q_arr, 10)
        .unwrap()
        .distance_metric(DistanceType::Cosine);
    let w_plan = w_scan.create_plan().await.unwrap();
    let _ = collect(
        w_plan.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    assert_eq!(
        sum_metric_by_name(&w_plan, DIRECT_TAKE_ROWS_METRIC),
        0,
        "warm prewarmed IVF must decline direct take"
    );
}

#[tokio::test]
async fn test_direct_take_srid_and_multi_segment_parity() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 16usize;

    let b0 = make_f32_batch(
        0,
        512,
        dim,
        |i| if i < 2 { 77 } else { 10 + (i as i32 % 40) },
        false,
    );
    let schema = b0.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b0)], schema.clone()),
        uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    ds.create_index(
        &["tenant"],
        IndexType::BTree,
        Some("tenant_btree".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let ivf_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(64),
        RQBuildParams::new(5),
    );
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &ivf_params,
        true,
    )
    .await
    .unwrap();

    let cold_session = Arc::new(Session::new(0, 0, Default::default()));
    let cold_ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(cold_session),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let q_arr = Float32Array::from(vec![0.5f32; dim]);
    let (ann, flat, _direct_rows, _parts) = run_ann_and_flat_parity(
        &cold_ds,
        &q_arr,
        "tenant = 77",
        5,
        DistanceType::L2,
        None,
        Some(2),
    )
    .await;
    assert_eq!(ann.len(), 2);
    assert_eq!(ann.len(), flat.len());
    for ((ar, ad), (fr, fd)) in ann.iter().zip(flat.iter()) {
        assert_eq!(ar, fr);
        assert!((ad - fd).abs() < 1e-4);
    }
}
#[tokio::test]
async fn test_direct_take_preserves_request_planner_preload_overlap() {
    // Gate 1 r3 Mandatory Verification Item #1:
    // Verify `IVFIndex::preloads_partitions()` is true when RequestPlanner is enabled
    // (WaRP / request-planned preload path), ensuring `would_lose_overlap` prevents
    // blocking on a pending prefilter!
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 16usize;

    let b0 = make_f32_batch(0, 512, dim, |i| if i < 16 { 5 } else { 100 }, false);
    let schema = b0.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b0)], schema),
        uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let ivf_params = VectorIndexParams::ivf_flat(32, DistanceType::L2);
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &ivf_params,
        true,
    )
    .await
    .unwrap();

    let session = Session::new(0, 0, Default::default())
        .with_ivf_request_planner(Some(RequestPlannerConfig::default()));
    let ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(Arc::new(session)),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    // Confirm the opened IVF_FLAT index actually enables request-planned partition preloads!
    let vec_uuid = ds.load_indices().await.unwrap()[0].uuid;
    let opened = crate::index::loading::DatasetIndexInternalExt::open_vector_index(
        ds.as_ref(),
        "vec",
        &vec_uuid,
        &lance_index::metrics::NoOpMetricsCollector,
    )
    .await
    .unwrap();
    assert!(
        opened.preloads_partitions(),
        "IVF_FLAT with RequestPlannerConfig must report preloads_partitions() == true"
    );

    let q_arr = Float32Array::from(vec![0.3f32; dim]);
    // No scalar index on `tenant` -> prefilter is pending (`FilteredReadExec`). Because
    // `preloads_partitions()` is true, O6A MUST bypass direct take (`direct_rows == 0`) to
    // preserve RequestPlanner partition-preload overlap while still returning 5 valid matches!
    let (ann, _flat, direct_rows, parts) =
        run_ann_and_flat_parity(&ds, &q_arr, "tenant = 5", 5, DistanceType::L2, None, None).await;
    assert_eq!(
        direct_rows, 0,
        "pending prefilter on RequestPlanner preload path must preserve overlap and skip direct take"
    );
    assert!(parts > 0, "standard IVF path must search partitions");
    assert_eq!(ann.len(), 5);
    for (rid, dist) in &ann {
        assert!(*rid < 16, "returned row {rid} must satisfy tenant = 5");
        assert!(dist.is_finite());
    }
}

#[tokio::test]
async fn test_direct_take_hamming_binary_vectors_parity() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 16usize; // 128-bit binary vectors stored as FixedSizeList<UInt8, 16>

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tenant", DataType::Int32, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, false)),
                dim as i32,
            ),
            false,
        ),
    ]));
    let n = 1024usize;
    let ids = Int32Array::from_iter_values(0..n as i32);
    let tenants = Int32Array::from_iter_values(
        (0..n).map(|i| if i < 20 { 9 } else { 100 + (i as i32 % 30) }),
    );
    let vals = UInt8Array::from_iter_values((0..n * dim).map(|x| ((x * 37 + 13) % 256) as u8));
    let vecs = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::UInt8, false)),
        dim as i32,
        Arc::new(vals),
        None,
    )
    .unwrap();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(ids), Arc::new(tenants), Arc::new(vecs)],
    )
    .unwrap();

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["tenant"],
        IndexType::BTree,
        Some("tenant_btree".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let ivf_params = VectorIndexParams::ivf_flat(32, DistanceType::Hamming);
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &ivf_params,
        true,
    )
    .await
    .unwrap();

    let cold_session = Arc::new(Session::new(0, 0, Default::default()));
    let cold_ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(cold_session),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let q = UInt8Array::from(vec![0xAAu8; dim]);

    let mut ann_scan = cold_ds.scan();
    ann_scan
        .with_row_id()
        .project(&["id"])
        .unwrap()
        .filter("tenant = 9")
        .unwrap()
        .prefilter(true)
        .nearest("vec", &q, 5)
        .unwrap()
        .distance_metric(DistanceType::Hamming);
    let ann_batch = ann_scan.try_into_batch().await.unwrap();

    let mut flat_scan = cold_ds.scan();
    flat_scan
        .with_row_id()
        .project(&["id"])
        .unwrap()
        .filter("tenant = 9")
        .unwrap()
        .prefilter(true)
        .nearest("vec", &q, 5)
        .unwrap()
        .distance_metric(DistanceType::Hamming)
        .use_index(false);
    let flat_batch = flat_scan.try_into_batch().await.unwrap();

    let ann_rids = ann_batch
        .column_by_name(ROW_ID)
        .unwrap()
        .as_primitive::<arrow::datatypes::UInt64Type>();
    let flat_rids = flat_batch
        .column_by_name(ROW_ID)
        .unwrap()
        .as_primitive::<arrow::datatypes::UInt64Type>();
    let ann_dists = ann_batch
        .column_by_name(DIST_COL)
        .unwrap()
        .as_primitive::<Float32Type>();
    let flat_dists = flat_batch
        .column_by_name(DIST_COL)
        .unwrap()
        .as_primitive::<Float32Type>();
    assert_eq!(ann_rids.values(), flat_rids.values());
    assert_eq!(ann_dists.values(), flat_dists.values());
}

#[tokio::test]
async fn test_direct_take_rejects_inexact_scalar_prefilter_overestimate() {
    use lance_select::{IndexExprResult, RowAddrMask, RowAddrTreeMap};

    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 16usize;

    let b0 = make_f32_batch(0, 512, dim, |i| if i < 20 { 42 } else { 100 }, false);
    let schema = b0.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b0)], schema),
        uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let ivf_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(128),
        RQBuildParams::new(5),
    );
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &ivf_params,
        true,
    )
    .await
    .unwrap();

    let cold_session = Arc::new(Session::new(0, 0, Default::default()));
    let cold_ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(cold_session),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let idx_meta = cold_ds.load_indices().await.unwrap();
    let vec_meta = idx_meta
        .iter()
        .find(|i| i.name == "vec_idx")
        .unwrap()
        .clone();

    // Construct an INEXACT `IndexExprResult` (lower = empty, upper = 20 rows in frag 0),
    // simulating a ZoneMap / BloomFilter overestimate that has NOT undergone residual recheck.
    let mut upper_tree = RowAddrTreeMap::new();
    for r in 0..20u64 {
        upper_tree.insert(r);
    }
    let inexact = IndexExprResult::at_most(RowAddrMask::from_allowed(upper_tree));
    assert!(!inexact.is_exact());
    let mut covered = roaring::RoaringBitmap::new();
    covered.insert(0);
    let wire = lance_select::result::IndexExprResultWireFormat::default();
    let batch = inexact.serialize(&covered, wire).unwrap();
    let mem_src = datafusion::datasource::memory::MemorySourceConfig::try_new_exec(
        &[vec![batch]],
        wire.schema().clone(),
        None,
    )
    .unwrap();

    let q_arr = Float32Array::from(vec![0.4f32; dim]);
    let query = lance_index::vector::Query {
        column: "vec".to_string(),
        key: Arc::new(q_arr),
        k: 5,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 1,
        maximum_nprobes: None,
        search_effort: 0.5,
        ef: None,
        refine_factor: None,
        metric_type: Some(DistanceType::Cosine),
        use_index: true,
        query_parallelism: 0,
        dist_q_c: 0.0,
        approx_mode: lance_index::vector::ApproxMode::Accurate,
        segment_ef: Default::default(),
        rq_graph_scoring: Default::default(),
    };
    let part_exec = Arc::new(
        super::ANNIvfPartitionExec::try_new(cold_ds.clone(), vec![vec_meta.uuid], query.clone())
            .unwrap(),
    );
    let sub_exec: Arc<dyn ExecutionPlan> = Arc::new(
        super::ANNIvfSubIndexExec::try_new(
            part_exec,
            cold_ds,
            vec![vec_meta],
            query,
            crate::io::exec::utils::PreFilterSource::ScalarIndexQuery(mem_src),
        )
        .unwrap(),
    );
    let _ = collect(
        sub_exec.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    assert_eq!(
        sum_metric_by_name(&sub_exec, DIRECT_TAKE_ROWS_METRIC),
        0,
        "inexact upper-bound scalar prefilter MUST NOT trigger O6A direct take"
    );
    assert!(
        sum_metric_by_name(&sub_exec, "partitions_searched") > 0,
        "inexact prefilter must fall back to standard IVF search"
    );
}

#[tokio::test]
async fn test_direct_take_multi_segment_delta_parity() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 16usize;

    let b0 = make_f32_batch(0, 512, dim, |i| if i < 10 { 88 } else { 100 }, false);
    let schema = b0.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b0)], schema.clone()),
        uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["tenant"],
        IndexType::BTree,
        Some("tenant_btree".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let ivf_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(64),
        RQBuildParams::new(5),
    );
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &ivf_params,
        true,
    )
    .await
    .unwrap();

    // Append a 2nd fragment containing 8 more tenant == 88 rows and create a 2nd delta segment!
    let b1 = make_f32_batch(512, 512, dim, |i| if i < 8 { 88 } else { 200 }, false);
    ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b1)], schema),
        uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.optimize_indices(&lance_index::optimize::OptimizeOptions::append())
        .await
        .unwrap();

    let cold_session = Arc::new(Session::new(0, 0, Default::default()));
    let cold_ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(cold_session),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let vec_segs: Vec<_> = cold_ds
        .load_indices()
        .await
        .unwrap()
        .iter()
        .filter(|i| i.name == "vec_idx")
        .cloned()
        .collect();
    assert_eq!(vec_segs.len(), 2, "expected 2 delta IVF_RQ segments");

    let q_arr = Float32Array::from(vec![0.6f32; dim]);
    // k=250 guarantees Cosine AutoProbePolicy min_probes >= 28 per segment (56 total >> 28.0)
    // deterministically across both delta segments regardless of k-means seed.
    let (ann, flat, direct_rows, parts) = run_ann_and_flat_parity(
        &cold_ds,
        &q_arr,
        "tenant = 88",
        250,
        DistanceType::Cosine,
        None,
        Some(2),
    )
    .await;
    assert_eq!(direct_rows, 18, "10 rows in seg0 + 8 rows in seg1");
    assert_eq!(
        parts, 0,
        "multi-segment direct take must issue 0 IVF probes"
    );
    assert_eq!(ann.len(), flat.len());
    for ((ar, ad), (fr, fd)) in ann.iter().zip(flat.iter()) {
        assert_eq!(ar, fr);
        assert!((ad - fd).abs() < 1e-4);
    }
}

#[tokio::test]
async fn test_direct_take_post_wave1_tier2_replaces_wave1_with_exact_results() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 32usize;

    // 4 fragments × 512 rows = 2,048 rows.
    // Put 24 clustered `tenant = 77` rows in fragment 0 pointing toward -e_0 while
    // the query points toward +e_0, so Wave 1 (small k=10 -> min_probes < 14 -> Pre-Wave-1
    // declined) finds < k rows and Post-Wave-1 Tier 2 MUST discard Wave 1 and return
    // pure exact flat-matching distances!
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tenant", DataType::Int32, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, false)),
                dim as i32,
            ),
            false,
        ),
    ]));
    let make_batch = |start: i32, frag: usize| {
        let mut ids = Vec::with_capacity(512);
        let mut tenants = Vec::with_capacity(512);
        let mut vals = Vec::with_capacity(512 * dim);
        for i in 0..512usize {
            ids.push(start + i as i32);
            let is_target = frag == 0 && i < 24;
            tenants.push(if is_target { 77 } else { 100 + (i as i32 % 40) });
            for d in 0..dim {
                if is_target {
                    // Point away from +e_0 so target rows live in far IVF partitions.
                    let v = if d == 0 {
                        -1.0
                    } else {
                        (((i * 19 + d * 7) % 41) as f32) / 100.0
                    };
                    vals.push(v);
                } else {
                    let v = if d == 0 {
                        0.5 + (((frag * 31 + i) % 50) as f32) / 50.0
                    } else {
                        ((((start as usize + i) * 37 + d * 13) % 97) as f32) / 97.0 - 0.5
                    };
                    vals.push(v);
                }
            }
        }
        let vec_arr = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            dim as i32,
            Arc::new(Float32Array::from(vals)),
            None,
        )
        .unwrap();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(tenants)),
                Arc::new(vec_arr),
            ],
        )
        .unwrap()
    };

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(make_batch(0, 0))], schema.clone()),
        uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for f in 1..4 {
        ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch((f * 512) as i32, f))], schema.clone()),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }
    ds.create_index(
        &["tenant"],
        IndexType::BTree,
        Some("tenant_btree".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let ivf_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(128),
        RQBuildParams::new(5),
    );
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &ivf_params,
        true,
    )
    .await
    .unwrap();

    let warm_wave1_session = Arc::new(Session::new(
        64 * 1024 * 1024,
        64 * 1024 * 1024,
        Default::default(),
    ));
    let ds_tier2 = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(warm_wave1_session),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );

    let mut q_vals = vec![0.0f32; dim];
    q_vals[0] = 1.0;
    let q_arr = Float32Array::from(q_vals);

    // Pre-warm ONLY Wave-1's top partitions around +e_0 with an unfiltered query so
    // `cold_min_probes == 0` on the filtered query below: this GUARANTEES Tier 1 declines,
    // Wave 1 genuinely executes (`parts == warm_parts > 0`) and finds < k matches, and
    // Post-Wave-1 Tier 2 alone fires (`direct_rows == 24`), discards Wave 1, and returns
    // exact flat top-10!
    let mut warm_scan = ds_tier2.scan();
    warm_scan
        .nearest("vec", &q_arr, 10)
        .unwrap()
        .distance_metric(DistanceType::Cosine);
    let warm_plan = warm_scan.create_plan().await.unwrap();
    let _ = collect(
        warm_plan.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    let warm_parts = sum_metric_by_name(&warm_plan, "partitions_searched");
    assert!(
        warm_parts > 0 && warm_parts < 128,
        "Unfiltered warm-up must search Wave-1 subset of 128 partitions (got {warm_parts})"
    );

    let (ann, flat, direct_rows, parts) = run_ann_and_flat_parity(
        &ds_tier2,
        &q_arr,
        "tenant = 77",
        10,
        DistanceType::Cosine,
        None,
        None,
    )
    .await;
    assert_eq!(
        parts, warm_parts,
        "Wave 1 must execute (Tier 1 declines when Wave 1 is warm) and Tier 2 must bypass late-wave storm (searched {parts} vs wave1 {warm_parts}, direct_rows {direct_rows})"
    );
    assert_eq!(
        direct_rows, 24,
        "Post-Wave-1 Tier 2 must score all 24 surviving rows"
    );
    assert_eq!(ann.len(), 10);
    assert_eq!(ann.len(), flat.len());
    for ((ar, ad), (fr, fd)) in ann.iter().zip(flat.iter()) {
        assert_eq!(ar, fr, "Tier 2 must return exact flat top-10 row IDs");
        assert!(
            (ad - fd).abs() < 1e-4,
            "Tier 2 must return pure exact distances without approximate Wave-1 mixing: ann={ad} vs flat={fd}"
        );
    }

    // Also exercise the Tier-2 DECLINE -> late_search fallback path on a 2-segment delta table
    // (`has_cold_late_budget == true` with a larger clustered group where Tier 2 declines after
    // Wave 1) to prove `ANNIvfEarlySearchResults::wait_for_minimum_to_finish` never deadlocks!
    let dir2 = TempStrDir::default();
    let uri2 = dir2.as_str();
    let mut ds2 = Dataset::write(
        RecordBatchIterator::new(vec![Ok(make_batch(0, 0))], schema.clone()),
        uri2,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds2.create_index(
        &["tenant"],
        IndexType::BTree,
        Some("tenant_btree".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let ivf_small = VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(16),
        RQBuildParams::new(5),
    );
    ds2.create_index(
        &["vec"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &ivf_small,
        true,
    )
    .await
    .unwrap();
    // Second delta segment where `tenant = 77` also exists, so 2 deltas hit `late_search`
    // after Tier 2 declines (`nlist = 16`, so `exp_cold_probes <= 12 < 2 * 14 = 28`).
    ds2 = Dataset::write(
        RecordBatchIterator::new(vec![Ok(make_batch(512, 0))], schema),
        uri2,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds2.optimize_indices(&lance_index::optimize::OptimizeOptions::append())
        .await
        .unwrap();
    let cold_ds2 = Arc::new(
        DatasetBuilder::from_uri(uri2)
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::new(0, 0, Default::default()))),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let (ann2, _flat2, direct_rows2, parts2) = run_ann_and_flat_parity(
        &cold_ds2,
        &q_arr,
        "tenant = 77",
        10,
        DistanceType::Cosine,
        None,
        None,
    )
    .await;
    assert_eq!(direct_rows2, 0, "Tier 2 must decline on tiny nlist=16");
    assert!(
        parts2 > 0,
        "standard late search must complete without deadlock"
    );
    assert_eq!(ann2.len(), 10);
}

#[tokio::test]
async fn test_direct_take_falls_back_on_nested_vector_and_tight_memory_pool() {
    use arrow_array::StructArray;
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    // 1. Tight DataFusion MemoryPool must return `None` from upfront reservation rather than
    //    aborting the query with an OOM error.
    let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512));
    assert!(
        crate::io::exec::knn::direct_take::try_reserve_direct_take_memory(&tiny_pool, 4096)
            .is_none(),
        "tight memory pool must cleanly decline direct take reservation so IVF fallback runs"
    );
    let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    assert!(
        crate::io::exec::knn::direct_take::try_reserve_direct_take_memory(&ample_pool, 4096)
            .is_some()
    );

    // 2. Nested struct vector column (`data.embedding`) must cleanly fall back to standard IVF
    //    instead of failing inside direct take's top-level `column_by_name`.
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 16usize;
    let vec_field = Arc::new(Field::new(
        "embedding",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, false)),
            dim as i32,
        ),
        false,
    ));
    let struct_field = Field::new(
        "data",
        DataType::Struct(vec![vec_field.clone()].into()),
        false,
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tenant", DataType::Int32, false),
        struct_field,
    ]));

    let ids: Vec<i32> = (0..512).collect();
    let tenants: Vec<i32> = (0..512).map(|i| if i < 20 { 42 } else { 100 }).collect();
    let mut vals = Vec::with_capacity(512 * dim);
    for i in 0..512usize {
        for d in 0..dim {
            vals.push((((i * 23 + d * 11) % 79) as f32) / 79.0 + 0.05);
        }
    }
    let fsl = Arc::new(
        FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            dim as i32,
            Arc::new(Float32Array::from(vals)),
            None,
        )
        .unwrap(),
    );
    let data_arr = Arc::new(StructArray::from(vec![(vec_field, fsl as ArrayRef)]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(Int32Array::from(tenants)),
            data_arr,
        ],
    )
    .unwrap();

    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["tenant"],
        IndexType::BTree,
        Some("tenant_btree".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let ivf_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(64),
        RQBuildParams::new(5),
    );
    ds.create_index(
        &["data.embedding"],
        IndexType::Vector,
        Some("nested_vec_idx".to_string()),
        &ivf_params,
        true,
    )
    .await
    .unwrap();

    let cold_ds = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::new(0, 0, Default::default()))),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let q_arr = Float32Array::from(vec![0.4f32; dim]);
    let mut scan = cold_ds.scan();
    scan.with_row_id()
        .project(&["id"])
        .unwrap()
        .filter("tenant = 42")
        .unwrap()
        .prefilter(true)
        .nearest("data.embedding", &q_arr, 10)
        .unwrap()
        .distance_metric(DistanceType::Cosine);
    let plan = scan.create_plan().await.unwrap();
    let batches = datafusion::physical_plan::collect(
        plan.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .expect("nested vector column query must fall back to IVF without error");
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, 10);
    let direct_rows = sum_metric_by_name(&plan, DIRECT_TAKE_ROWS_METRIC);
    let parts = sum_metric_by_name(&plan, "partitions_searched");
    assert_eq!(
        direct_rows, 0,
        "nested dotted vector column must bypass O6A"
    );
    assert!(
        parts > 0,
        "nested dotted vector column must run standard IVF"
    );
}

#[tokio::test]
async fn test_direct_take_ignores_cold_empty_segment_when_matching_segment_is_warm() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 16usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tenant", DataType::Int32, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, false)),
                dim as i32,
            ),
            false,
        ),
    ]));

    let make_batch = |start: i32, with_target_tenants: bool| {
        let n = 1024usize;
        let mut ids = Vec::with_capacity(n);
        let mut tenants = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n * dim);
        for i in 0..n {
            ids.push(start + i as i32);
            let t = if with_target_tenants && i < 24 {
                77
            } else if with_target_tenants && (24..48).contains(&i) {
                55
            } else {
                1000 + (i as i32 % 40)
            };
            tenants.push(t);
            for d in 0..dim {
                let v = if d == 0 {
                    0.8 + ((i % 20) as f32) / 100.0
                } else {
                    ((((start as usize + i) * 37 + d * 13) % 97) as f32) / 97.0 - 0.5
                };
                vals.push(v);
            }
        }
        let vec_arr = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            dim as i32,
            Arc::new(Float32Array::from(vals)),
            None,
        )
        .unwrap();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(tenants)),
                Arc::new(vec_arr),
            ],
        )
        .unwrap()
    };

    // Segment 0 owns ALL rows of `tenant = 77` and `tenant = 55`.
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(make_batch(0, true))], schema.clone()),
        uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["tenant"],
        IndexType::BTree,
        Some("tenant_btree".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let ivf_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(64),
        RQBuildParams::new(5),
    );
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &ivf_params,
        true,
    )
    .await
    .unwrap();

    // Segment 1 (appended delta) owns ZERO rows of `tenant = 77` or `tenant = 55`.
    ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(make_batch(1024, false))], schema.clone()),
        uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.optimize_indices(&lance_index::optimize::OptimizeOptions::append())
        .await
        .unwrap();

    let session = Arc::new(Session::new(
        64 * 1024 * 1024,
        64 * 1024 * 1024,
        Default::default(),
    ));
    let ds_warm = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(session),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );

    let mut q_vals = vec![0.0f32; dim];
    q_vals[0] = 1.0;
    let q_arr = Float32Array::from(q_vals);

    // Pre-warm ONLY Segment 0's IVF partitions via `tenant = 55` (which does not exist in
    // Segment 1, so Segment 1 is skipped and remains 100% cold).
    let mut warm_scan = ds_warm.scan();
    warm_scan
        .filter("tenant = 55")
        .unwrap()
        .prefilter(true)
        .nearest("vec", &q_arr, 10)
        .unwrap()
        .distance_metric(DistanceType::Cosine)
        .minimum_nprobes(64)
        .maximum_nprobes(64);
    let _ = warm_scan.try_into_batch().await.unwrap();

    // Query `tenant = 77` (all 24 matching rows live in warm Segment 0; cold Segment 1 is empty).
    // Empty Segment 1 must NOT count as cold IVF work, so O6A must decline and use warm Segment 0!
    let mut scan = ds_warm.scan();
    scan.with_row_id()
        .project(&["id"])
        .unwrap()
        .filter("tenant = 77")
        .unwrap()
        .prefilter(true)
        .nearest("vec", &q_arr, 10)
        .unwrap()
        .distance_metric(DistanceType::Cosine);
    let plan = scan.create_plan().await.unwrap();
    let batches = collect(
        plan.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, 10);
    let direct_rows = sum_metric_by_name(&plan, DIRECT_TAKE_ROWS_METRIC);
    let parts = sum_metric_by_name(&plan, "partitions_searched");
    assert_eq!(
        direct_rows, 0,
        "cold empty delta segment must NOT trigger direct take when matching segment is warm"
    );
    assert!(
        parts > 0,
        "warm matching segment must serve query via standard IVF"
    );
}
