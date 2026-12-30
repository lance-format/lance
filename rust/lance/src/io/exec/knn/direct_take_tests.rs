// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::types::{Float32Type, Int32Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch,
    RecordBatchIterator, UInt8Array, cast::AsArray,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Schema};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::{ExecutionPlan, collect};
use lance_arrow::FixedSizeListArrayExt;
use lance_core::ROW_ID;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_index::vector::DIST_COL;
use lance_index::vector::bq::RQBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_linalg::distance::DistanceType;
use rstest::rstest;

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

fn output_rows_of_node(plan: &Arc<dyn ExecutionPlan>, name_prefix: &str) -> Option<usize> {
    if plan.name().starts_with(name_prefix) {
        return plan.metrics()?.output_rows();
    }
    plan.children()
        .into_iter()
        .find_map(|child| output_rows_of_node(child, name_prefix))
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
    // Fragment 0 has clustered tenant == 42 on rows 0..130 (with rows 0..4 containing outer null,
    // inner child null, NaN, and Inf to prove KeepFiniteVectors bit-for-bit parity!).
    let b0 = make_f32_batch(
        0,
        512,
        dim,
        |i| if i < 130 { 42 } else { 100 + (i as i32 % 50) },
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

    // 1. Exact top-120 parity vs flat (k=120 < 128 indexed rows so M > k does not invoke the
    // unbounded `<= k` unseen-row shortcut, while Cosine AutoProbePolicy min_probes >= 28 >> 14.1
    // deterministically triggers Tier 1 across all k-means seeds, testing bad vectors,
    // deletions, unindexed tail, and Cosine 2.0/0.5 scaling!).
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
    assert_eq!(direct_rows, 128, "130 indexed rows minus 2 deleted rows");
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
    assert_eq!(ann.len(), 120);
    assert!(flat_finite.len() >= 119 && flat_finite.len() <= 120);
    for ((ar, ad), (fr, fd)) in ann.iter().zip(flat_finite.iter()) {
        assert_eq!(ar, fr, "row id mismatch vs exact flat oracle");
        assert!(
            (ad - fd).abs() < 1e-4,
            "Cosine distance scale mismatch: ann={ad} vs flat={fd}"
        );
    }

    // 2. Distance range [lower_bound, upper_bound) parity on quantized Cosine scale!
    // Even with k=200 >= 128, distance_range disables the unseen-row shortcut so O6A fires.
    let lb = flat_finite[2].1;
    let ub = flat_finite[7].1;
    let (ann_r, flat_r, direct_rows_r, parts_r) = run_ann_and_flat_parity(
        &cold_ds,
        &q_arr,
        "tenant = 42",
        200,
        DistanceType::Cosine,
        Some((Some(lb), Some(ub))),
        None,
    )
    .await;
    assert_eq!(direct_rows_r, 128);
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
/// The direct take reads the rows its prefilter mask admits, and that mask is
/// built in the domain the index's segments store. On a stable-row-id dataset
/// an address-domain index therefore hands it row *addresses*, which it must
/// take by address and report as row ids.
///
/// `test_direct_take_srid_and_multi_segment_parity` cannot see this: its 512
/// rows are one fragment, where a row's address and its id are the same
/// number. Matching rows in a later fragment are what tells the two apart.
#[tokio::test]
async fn test_direct_take_reports_row_ids_for_matches_outside_the_first_fragment() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 16usize;

    // 512 rows in two fragments, so the matching tenant lives in the second,
    // where its addresses (`1 << 32 | 254`) are nowhere near its row ids.
    let batch = make_f32_batch(
        0,
        512,
        dim,
        |i| if i >= 508 { 77 } else { 10 + (i as i32 % 40) },
        false,
    );
    let schema = batch.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            enable_stable_row_ids: true,
            max_rows_per_file: 256,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(ds.get_fragments().len() > 1);

    ds.create_index(
        &["tenant"],
        IndexType::BTree,
        Some("tenant_btree".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    // One partition, so the single probe this branch requires
    // (`plan_eligible_vector_byte_width` declines any explicit nprobes
    // override) is still exhaustive. Otherwise the assertions below would be
    // about recall rather than about which numbering system is reported.
    let ivf_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(1),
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
    let (ann, flat, direct_rows, _parts) = run_ann_and_flat_parity(
        &cold_ds,
        &q_arr,
        "tenant = 77",
        // 4 matching rows and k = 3: the refine pass rescores every candidate,
        // so the top 3 are exact and must equal the flat scan's.
        3,
        DistanceType::L2,
        None,
        Some(2),
    )
    .await;
    // Whether the cost model picks the direct take or standard IVF here is its
    // business -- under stable row ids it assumes maximal scatter and usually
    // picks IVF. Both arms of this branch return without the hit translation
    // the ordinary path applies, so the assertions below must hold either way.
    let _ = direct_rows;
    assert_eq!(ann.len(), flat.len(), "ann {ann:?} vs flat {flat:?}");
    assert!(!ann.is_empty());
    for ((ar, ad), (fr, fd)) in ann.iter().zip(flat.iter()) {
        assert_eq!(ar, fr, "ann reported {ar}, a flat scan reported {fr}");
        assert!((ad - fd).abs() < 1e-4);
    }
    // Every reported identifier must be a row id, not the address it was
    // ranked by: 512 rows means every live row id is below 512.
    assert!(
        ann.iter().all(|(row_id, _)| *row_id < 512),
        "row addresses leaked out of the direct take: {ann:?}"
    );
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
async fn test_direct_take_declines_partial_tagged_fri_segment_selection() {
    // Regression test for partial tagged-FRI segment selection (`with_index_segments([A])`
    // without `with_fragments`): two IVF_RQ segments contribute disjoint rows to the same
    // destination fragments after a tagged FRI compaction. Selecting only segment A with an
    // exact clustered BTree filter matching rows contributed by B MUST decline O6A
    // (`direct_take_rows == 0`) and return 0 rows (never leaking unselected contributor B!).
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 32usize;

    // Frag 0 (segment A): tenant = 10 on rows 0..24, tenant = 100 on rest.
    let b0 = make_f32_batch(0, 512, dim, |i| if i < 24 { 10 } else { 100 }, false);
    // Frag 1 (segment B): tenant = 20 on rows 0..24, tenant = 200 on rest.
    let b1 = make_f32_batch(512, 512, dim, |i| if i < 24 { 20 } else { 200 }, false);
    let schema = b0.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b0), Ok(b1)], schema),
        uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            max_rows_per_file: 512,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(ds.fragments().len(), 2);

    let ivf_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(32),
        RQBuildParams {
            num_bits: 5,
            ..Default::default()
        },
    );
    let mut segs = Vec::new();
    for frag_id in ds
        .fragments()
        .iter()
        .map(|f| f.id as u32)
        .collect::<Vec<_>>()
    {
        segs.push(
            crate::index::CreateIndexBuilder::new(
                &mut ds,
                &["vec"],
                IndexType::Vector,
                &ivf_params,
            )
            .name("vec_idx".into())
            .fragments(vec![frag_id])
            .execute_uncommitted()
            .await
            .unwrap(),
        );
    }
    let seg_a_uuid = segs[0].uuid;
    ds.commit_existing_index_segments("vec_idx", "vec", segs)
        .await
        .unwrap();

    // Perform a tagged FRI rewrite mapping source fragments [0, 1] into shared destinations.
    let read_version = ds.manifest.version;
    let old_fragments = ds.fragments().as_ref().clone();
    let (transition, new_fragments) = crate::index::frag_reuse_reader::tests::prepare(&ds).await;
    let frag_reuse_index = Some(
        crate::index::frag_reuse::frag_reuse_entry_appending(&ds, vec![transition])
            .await
            .unwrap(),
    );
    let mut ds = crate::dataset::CommitBuilder::new(Arc::new(ds))
        .execute(lance_table::transaction::Transaction::new(
            read_version,
            lance_table::transaction::Operation::Rewrite {
                groups: vec![lance_table::transaction::RewriteGroup {
                    old_fragments,
                    new_fragments,
                }],
                rewritten_indices: vec![],
                frag_reuse_index,
            },
            None,
        ))
        .await
        .unwrap();

    // Build BTree index on `tenant` so `tenant = 20` / `tenant = 10` yield exact clustered masks.
    ds.create_index(
        &["tenant"],
        IndexType::BTree,
        Some("tenant_btree".to_string()),
        &ScalarIndexParams::default(),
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
    let q_arr = Float32Array::from(vec![0.25f32; dim]);

    // Segment-only selection `[seg_a_uuid]` (no `with_fragments`) filtering for `tenant = 20`
    // (which lives exclusively in unselected contributor `seg_b`): MUST decline O6A and return 0!
    let mut scan_b = cold_ds.scan();
    scan_b
        .with_row_id()
        .project(&["id", "tenant"])
        .unwrap()
        .with_index_segments(vec![seg_a_uuid])
        .unwrap()
        .filter("tenant = 20")
        .unwrap()
        .prefilter(true)
        .nearest("vec", &q_arr, 10)
        .unwrap()
        .distance_metric(DistanceType::Cosine);
    let plan_b = scan_b.create_plan().await.unwrap();
    let batches_b = collect(
        plan_b.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    let rows_b: usize = batches_b.iter().map(|b| b.num_rows()).sum();
    assert_eq!(
        sum_metric_by_name(&plan_b, DIRECT_TAKE_ROWS_METRIC),
        0,
        "tagged FRI dataset must decline O6A"
    );
    assert_eq!(
        rows_b, 0,
        "segment-only FRI selection [A] must NEVER return rows contributed by unselected segment B"
    );

    // Same segment-only selection `[seg_a_uuid]` filtering for `tenant = 10` (owned by seg A):
    // returns 10 matching rows from seg A with `direct_take_rows == 0`.
    let mut scan_a = cold_ds.scan();
    scan_a
        .with_row_id()
        .project(&["id", "tenant"])
        .unwrap()
        .with_index_segments(vec![seg_a_uuid])
        .unwrap()
        .filter("tenant = 10")
        .unwrap()
        .prefilter(true)
        .nearest("vec", &q_arr, 10)
        .unwrap()
        .distance_metric(DistanceType::Cosine);
    let plan_a = scan_a.create_plan().await.unwrap();
    let batches_a = collect(
        plan_a.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    let rows_a: usize = batches_a.iter().map(|b| b.num_rows()).sum();
    assert_eq!(sum_metric_by_name(&plan_a, DIRECT_TAKE_ROWS_METRIC), 0);
    assert_eq!(rows_a, 10);
}

/// Four fragments of [`make_far_tenant_batch`] with an index on `tenant` and a vector
/// index of 128 partitions, in one or two segments.
async fn far_tenant_dataset(uri: &str, params: &VectorIndexParams, num_segments: usize) {
    let mut fragments = (0..4)
        .map(|frag| make_far_tenant_batch(frag as i32 * 512, frag, 32))
        .collect::<Vec<_>>();
    let schema = fragments[0].schema();
    if num_segments == 2 {
        // Move half of the rows of tenant 77 to the second segment.
        let swapped = [(0, 2), (2, 0)].map(|(own, other)| {
            let rows = [
                fragments[own].slice(0, 12),
                fragments[other].slice(12, 12),
                fragments[own].slice(24, 488),
            ];
            arrow::compute::concat_batches(&schema, &rows).unwrap()
        });
        [fragments[0], fragments[2]] = swapped;
    }
    let write = async |start: usize, mode| {
        let batches = fragments[start..start + 2]
            .iter()
            .cloned()
            .map(Ok)
            .collect::<Vec<_>>();
        let write_params = WriteParams {
            mode,
            max_rows_per_file: 512,
            ..Default::default()
        };
        Dataset::write(
            RecordBatchIterator::new(batches, schema.clone()),
            uri,
            Some(write_params),
        )
        .await
        .unwrap()
    };
    let mut dataset = write(0, WriteMode::Create).await;
    if num_segments == 1 {
        dataset = write(2, WriteMode::Append).await;
    }
    dataset
        .create_index(&["vec"], IndexType::Vector, None, params, true)
        .await
        .unwrap();
    if num_segments == 2 {
        dataset = write(2, WriteMode::Append).await;
        dataset
            .optimize_indices(&lance_index::optimize::OptimizeOptions::append())
            .await
            .unwrap();
    }
    dataset
        .create_index(
            &["tenant"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
}

async fn open_with_cache(uri: &str, cache_bytes: usize) -> Dataset {
    let session = Session::new(cache_bytes, cache_bytes, Default::default());
    DatasetBuilder::from_uri(uri)
        .with_session(Arc::new(session))
        .load()
        .await
        .unwrap()
}

/// The ten nearest rows of tenant 77 for each query, as (query, row id, distance bits),
/// with the rows read directly and the partitions searched.
async fn search_far_tenant(
    dataset: &Dataset,
    queries: &dyn Array,
    metric: DistanceType,
) -> (Vec<(i32, u64, u32)>, usize, usize) {
    let mut scan = dataset.scan();
    scan.with_row_id()
        .project(&["id"])
        .unwrap()
        .filter("tenant = 77")
        .unwrap()
        .prefilter(true)
        .nearest("vec", queries, 10)
        .unwrap()
        .distance_metric(metric);
    let plan = scan.create_plan().await.unwrap();
    let is_batch = queries.as_fixed_size_list_opt().is_some();
    let node = if is_batch {
        "ANNIvfBatch"
    } else {
        "ANNSubIndex"
    };
    let plan_text = scan.explain_plan(false).await.unwrap();
    assert!(plan_text.contains(node), "expected {node}:\n{plan_text}");
    let batches = collect(plan.clone(), Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let mut rows = Vec::new();
    for batch in batches {
        let query_indices = batch
            .column_by_name("query_index")
            .map(|column| column.as_primitive::<Int32Type>().clone());
        let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>();
        let distances = batch[DIST_COL].as_primitive::<Float32Type>();
        for i in 0..batch.num_rows() {
            let query = query_indices.as_ref().map_or(0, |column| column.value(i));
            rows.push((query, row_ids.value(i), distances.value(i).to_bits()));
        }
    }
    if is_batch {
        assert_eq!(output_rows_of_node(&plan, "ANNIvfBatch"), Some(rows.len()));
    }
    (
        rows,
        sum_metric_by_name(&plan, DIRECT_TAKE_ROWS_METRIC),
        sum_metric_by_name(&plan, "partitions_searched"),
    )
}

/// Search with both `queries` alone and in one batch. Every query must return the same
/// rows and distances either way, and the batch must read the rows directly once.
/// Returns the partitions searched for each query alone and for the batch.
async fn assert_batch_takes_like_single(
    dataset: &Dataset,
    queries: &FixedSizeListArray,
    metric: DistanceType,
    is_direct: [bool; 2],
) -> ([usize; 2], usize) {
    let mut expected = Vec::new();
    let mut single_partitions = [0; 2];
    for query_index in 0..2 {
        let query = queries.value(query_index);
        let (rows, direct_rows, partitions) = search_far_tenant(dataset, &query, metric).await;
        let expected_direct = if is_direct[query_index] { 24 } else { 0 };
        assert_eq!(direct_rows, expected_direct, "query {query_index}");
        assert_eq!(rows.len(), 10, "query {query_index}");
        expected.extend(
            rows.into_iter()
                .map(|(_, row_id, distance)| (query_index as i32, row_id, distance)),
        );
        single_partitions[query_index] = partitions;
    }
    let (rows, direct_rows, batch_partitions) = search_far_tenant(dataset, queries, metric).await;
    assert_eq!(direct_rows, 24, "one read for the batch");
    assert_eq!(rows, expected);
    (single_partitions, batch_partitions)
}

fn far_tenant_index(index_type: &str, metric: DistanceType) -> VectorIndexParams {
    let mut ivf = IvfBuildParams::new(128);
    // Enough training rows for 128 partitions of a quantized index.
    ivf.sample_rate = 2048 / 128;
    match index_type {
        "IVF_FLAT" => VectorIndexParams::with_ivf_flat_params(metric, ivf),
        "IVF_PQ" => VectorIndexParams::with_ivf_pq_params(metric, ivf, PQBuildParams::new(4, 8)),
        "IVF_SQ" => VectorIndexParams::with_ivf_sq_params(metric, ivf, SQBuildParams::default()),
        _ => unreachable!("{index_type}"),
    }
}

/// `-e_0`, among the rows of tenant 77, and `second * e_0`, which is far from them at 1.
fn far_tenant_queries(second: f32) -> FixedSizeListArray {
    let mut values = vec![0.0f32; 64];
    values[0] = -1.0;
    values[32] = second;
    FixedSizeListArray::try_new_from_values(Float32Array::from(values), 32).unwrap()
}

/// With an empty cache every query of a batch reads the few allowed rows, as it does
/// alone, and returns what a flat search returns.
#[rstest]
#[case::flat_l2("IVF_FLAT", DistanceType::L2, 1)]
#[case::pq_cosine("IVF_PQ", DistanceType::Cosine, 1)]
#[case::pq_l2_two_segments("IVF_PQ", DistanceType::L2, 2)]
#[case::pq_cosine_two_segments("IVF_PQ", DistanceType::Cosine, 2)]
#[case::sq_dot("IVF_SQ", DistanceType::Dot, 1)]
#[tokio::test]
async fn test_direct_take_serves_a_batch_like_single_queries(
    #[case] index_type: &str,
    #[case] metric: DistanceType,
    #[case] num_segments: usize,
) {
    let dir = TempStrDir::default();
    let params = far_tenant_index(index_type, metric);
    far_tenant_dataset(dir.as_str(), &params, num_segments).await;
    let dataset = Arc::new(open_with_cache(dir.as_str(), 0).await);
    let queries = far_tenant_queries(1.0);
    let partitions = assert_batch_takes_like_single(&dataset, &queries, metric, [true, true]).await;
    assert_eq!(partitions, ([0, 0], 0));

    for query_index in 0..queries.len() {
        let query = queries.value(query_index);
        let query = query.as_primitive::<Float32Type>();
        let (ann, flat, ..) =
            run_ann_and_flat_parity(&dataset, query, "tenant = 77", 10, metric, None, None).await;
        assert_eq!(ann.len(), flat.len());
        for ((_, distance), (_, flat_distance)) in ann.iter().zip(&flat) {
            approx::assert_relative_eq!(distance, flat_distance, max_relative = 1e-4);
        }
    }
}

/// The far-tenant table under an IVF_PQ index whose partitions 0 to 23 hold one row of
/// tenant 77 each and whose other 104 partitions hold the rest, so that `-e_0` first
/// probes all of the former and `+e_0` only some of the latter.
async fn split_far_tenant_dataset(uri: &str, num_segments: usize) -> Dataset {
    let centroids = make_far_tenant_batch(0, 0, 32)["vec"].slice(0, 128);
    let ivf =
        IvfBuildParams::try_with_centroids(128, Arc::new(centroids.as_fixed_size_list().clone()))
            .unwrap();
    let params =
        VectorIndexParams::with_ivf_pq_params(DistanceType::L2, ivf, PQBuildParams::new(4, 8));
    far_tenant_dataset(uri, &params, num_segments).await;
    open_with_cache(uri, 64 << 20).await
}

/// Load the `nprobes` partitions nearest to `query`.
async fn warm_partitions(dataset: &Dataset, query: &dyn Array, nprobes: usize) {
    let mut scan = dataset.scan();
    scan.nearest("vec", query, 1).unwrap().nprobes(nprobes);
    scan.try_into_batch().await.unwrap();
}

/// Each query of a batch decides by its own partitions. The first query finds its rows
/// in partitions that are in memory and keeps the distances of the index, the second one
/// reads the rows. A batch does not keep the partition rankings of both segments.
#[rstest]
#[case::one_segment(1)]
#[case::two_segments(2)]
#[tokio::test]
async fn test_direct_take_serves_only_the_cold_queries_of_a_batch(#[case] num_segments: usize) {
    let dir = TempStrDir::default();
    let dataset = split_far_tenant_dataset(dir.as_str(), num_segments).await;
    let queries = far_tenant_queries(1.0);
    warm_partitions(&dataset, &queries.value(0), 32).await;
    let (single, batch) =
        assert_batch_takes_like_single(&dataset, &queries, DistanceType::L2, [false, true]).await;
    assert!(single[0] >= 24 && single[1] == 0, "{single:?}");
    assert_eq!(batch, single[0]);
}

/// When all partitions are in memory, two segments search with the same normalized batch,
/// and every query returns what it returns alone. The second query has the direction of the
/// first one and another length.
#[tokio::test]
async fn test_cosine_batch_searches_two_segments_like_single_queries() {
    let dir = TempStrDir::default();
    let params = far_tenant_index("IVF_PQ", DistanceType::Cosine);
    far_tenant_dataset(dir.as_str(), &params, 2).await;
    let dataset = open_with_cache(dir.as_str(), 64 << 20).await;
    let queries = far_tenant_queries(-0.5);
    warm_partitions(&dataset, &queries.value(0), 128).await;

    let mut expected = Vec::new();
    for query_index in 0..2 {
        let query = queries.value(query_index);
        let (rows, ..) = search_far_tenant(&dataset, &query, DistanceType::Cosine).await;
        expected.extend(
            rows.into_iter()
                .map(|(_, row_id, distance)| (query_index as i32, row_id, distance)),
        );
    }
    let (rows, direct_rows, partitions) =
        search_far_tenant(&dataset, &queries, DistanceType::Cosine).await;
    assert_eq!(rows, expected);
    assert_eq!((rows.len(), direct_rows), (20, 0));
    assert!(partitions > 0);
}

/// Partitions that are not in memory lead to the direct take in whichever segment they
/// are, although a batch keeps the partition rankings of the first segment only.
#[rstest]
#[case::first_segment_in_memory(0)]
#[case::second_segment_in_memory(2)]
#[tokio::test]
async fn test_direct_take_counts_the_work_of_every_segment(#[case] first_fragment: usize) {
    let dir = TempStrDir::default();
    let dataset = split_far_tenant_dataset(dir.as_str(), 2).await;
    let queries = far_tenant_queries(1.0);
    for query_index in 0..2 {
        let mut scan = dataset.scan();
        scan.with_fragments(dataset.fragments()[first_fragment..first_fragment + 2].to_vec());
        scan.nearest("vec", &queries.value(query_index), 10)
            .unwrap();
        scan.nprobes(128).try_into_batch().await.unwrap();
    }
    let (single, batch) =
        assert_batch_takes_like_single(&dataset, &queries, DistanceType::L2, [true, true]).await;
    assert_eq!((single, batch), ([0, 0], 0));
}

/// The first partitions of the second query are in memory but hold fewer than ten allowed
/// rows, so the query reads all of them instead of the partitions of its late search.
#[rstest]
#[case::no_row_found(1.0, 1)]
#[case::some_rows_found(0.375, 1)]
#[case::two_segments(1.0, 2)]
#[tokio::test]
async fn test_direct_take_replaces_the_late_search_of_a_batch(
    #[case] second: f32,
    #[case] num_segments: usize,
) {
    let dir = TempStrDir::default();
    let dataset = split_far_tenant_dataset(dir.as_str(), num_segments).await;
    let queries = far_tenant_queries(second);
    warm_partitions(&dataset, &queries.value(1), 96).await;
    let (single, batch) =
        assert_batch_takes_like_single(&dataset, &queries, DistanceType::L2, [true, true]).await;
    assert!(single[0] == 0 && single[1] > 0, "{single:?}");
    assert_eq!(batch, single[1]);
}

#[tokio::test]
async fn test_direct_take_declines_unbounded_le_k_mask_and_early_exits_scattered() {
    // Regression tests for:
    // (1) Tier 1 unbounded `M <= k` exclusion: with k=2 and 2 matching rows (1 NaN + 1 finite),
    //     unbounded query MUST decline O6A (`direct_take_rows == 0`) so standard IVF's
    //     `LateSearchBudget` unseen-row shortcut runs, and it leaves out the NaN row the index
    //     never held; adding a distance bound disables the shortcut and enables O6A
    //     (`direct_take_rows == 2`, 1 finite row). Both return the same row.
    // (2) Early O(1) scattered rejection: `estimate_take_io` returns `None` as soon as
    //     `distinct_fragments > MAX_DIRECT_TAKE_FRAGMENTS` (5 fragments) and `Some` at 4.
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 32usize;

    // Row 2 has NaN (from `inject_bad_vectors = true`), row 4 is finite -> tenant = 99 has 2 rows.
    let b0 = make_f32_batch(
        0,
        1024,
        dim,
        |i| {
            if i == 2 || i == 4 {
                99
            } else {
                100 + (i as i32 % 40)
            }
        },
        true,
    );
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
    ds.create_index(
        &["tenant"],
        IndexType::BTree,
        Some("tenant_btree".to_string()),
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    // Random training can put all 64 partitions in the first wave, skipping late search.
    // With +/- unit axes the negative query selects the 32 negative axes, including
    // row 4's partition. This also leaves enough cold probes to favor bounded direct take.
    let mut centers = vec![0.0f32; 2 * dim * dim];
    for i in 0..dim {
        centers[i * dim + i] = 1.0;
        centers[(dim + i) * dim + i] = -1.0;
    }
    let centroids =
        FixedSizeListArray::try_new_from_values(Float32Array::from(centers), dim as i32).unwrap();
    let ivf_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::try_with_centroids(2 * dim, Arc::new(centroids)).unwrap(),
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
    let q_arr = Float32Array::from(vec![-0.25f32; dim]);

    // Unbounded k=2 on 2-row mask (1 NaN + 1 finite): O6A MUST decline so unseen-row shortcut runs!
    let mut unbounded = cold_ds.scan();
    unbounded
        .with_row_id()
        .project(&["id"])
        .unwrap()
        .filter("tenant = 99")
        .unwrap()
        .prefilter(true)
        .nearest("vec", &q_arr, 2)
        .unwrap()
        .distance_metric(DistanceType::Cosine);
    let u_plan = unbounded.create_plan().await.unwrap();
    let u_batches = collect(
        u_plan.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    let result = arrow::compute::concat_batches(&u_plan.schema(), &u_batches).unwrap();
    assert_eq!(
        sum_metric_by_name(&u_plan, DIRECT_TAKE_ROWS_METRIC),
        0,
        "unbounded M <= k mask must decline O6A in Tier 1 too"
    );
    assert_eq!(
        result.num_rows(),
        1,
        "standard IVF unseen-row shortcut must leave out the NaN row the index never held"
    );
    assert_eq!(result["id"].as_ref(), &Int32Array::from(vec![4]));
    let distances = result[DIST_COL].as_primitive::<Float32Type>();
    assert!(distances.value(0).is_finite());

    // Adding an upper distance bound disables the unseen-row shortcut -> O6A fires on cold IVF_RQ!
    let cold_ds2 = Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::new(0, 0, Default::default()))),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let mut bounded = cold_ds2.scan();
    bounded
        .with_row_id()
        .project(&["id"])
        .unwrap()
        .filter("tenant = 99")
        .unwrap()
        .prefilter(true)
        .nearest("vec", &q_arr, 2)
        .unwrap()
        .distance_metric(DistanceType::Cosine)
        .distance_range(None, Some(2.0));
    let b_plan = bounded.create_plan().await.unwrap();
    let b_batches = collect(
        b_plan.clone(),
        Arc::new(datafusion::execution::TaskContext::default()),
    )
    .await
    .unwrap();
    let bounded_result = arrow::compute::concat_batches(&b_plan.schema(), &b_batches).unwrap();
    assert_eq!(
        sum_metric_by_name(&b_plan, DIRECT_TAKE_ROWS_METRIC),
        2,
        "bounded M <= k mask disables unseen-row shortcut and allows O6A"
    );
    assert_eq!(
        bounded_result.num_rows(),
        1,
        "direct take filters out the NaN row"
    );
    assert_eq!(bounded_result["id"].as_ref(), &Int32Array::from(vec![4]));
    assert!(
        bounded_result[DIST_COL]
            .as_primitive::<Float32Type>()
            .value(0)
            .is_finite()
    );

    // Verify `mask_has_bounded_fragments` + `estimate_take_io` reject on the 5th fragment
    // (`> MAX_DIRECT_TAKE_FRAGMENTS`) and on `RowAddrSelection::Full` BEFORE cardinality scans.
    let mut tree_4 = lance_select::RowAddrTreeMap::new();
    for frag in 0u64..4 {
        tree_4.insert(frag << 32);
    }
    let mask_4 = lance_select::RowAddrMask::from_allowed(tree_4);
    assert!(super::direct_take::mask_has_bounded_fragments(&mask_4));
    let est_4 = super::direct_take::estimate_take_io(cold_ds.as_ref(), &mask_4, 4, dim * 4);
    assert!(
        est_4.is_some_and(|e| e.distinct_fragments == 4),
        "4-fragment mask must remain eligible for cost evaluation"
    );

    let mut tree_5 = lance_select::RowAddrTreeMap::new();
    for frag in 0u64..5 {
        tree_5.insert(frag << 32);
    }
    let mask_5 = lance_select::RowAddrMask::from_allowed(tree_5);
    assert!(!super::direct_take::mask_has_bounded_fragments(&mask_5));
    assert!(
        super::direct_take::estimate_take_io(cold_ds.as_ref(), &mask_5, 5, dim * 4).is_none(),
        "5-fragment scattered mask must early-exit immediately with None"
    );

    let mut tree_full = lance_select::RowAddrTreeMap::new();
    tree_full.insert_fragment(0);
    let mask_full = lance_select::RowAddrMask::from_allowed(tree_full);
    assert!(!super::direct_take::mask_has_bounded_fragments(&mask_full));
    assert!(
        super::direct_take::estimate_take_io(cold_ds.as_ref(), &mask_full, 10, dim * 4).is_none(),
        "Full fragment selection must reject without panicking on iter_runs"
    );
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

    let b0 = make_f32_batch(0, 2048, dim, |i| if i < 130 { 88 } else { 100 }, false);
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

    // Append a 2nd fragment containing 130 more tenant == 88 rows and create a 2nd delta segment!
    let b1 = make_f32_batch(2048, 2048, dim, |i| if i < 130 { 88 } else { 200 }, false);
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
    // k=250 (< 260 surviving rows, so M > k does not invoke the unbounded `<= k` shortcut)
    // guarantees Cosine AutoProbePolicy min_probes >= 28 per segment (>= 56 total >> 28.0)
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
    assert_eq!(direct_rows, 260, "130 rows in seg0 + 130 rows in seg1");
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

/// 512 rows. Only fragment 0 contains tenant 77. Its 24 vectors point to `-e_0`, away
/// from all others and from a query at `+e_0`, so that they live in far IVF partitions.
fn make_far_tenant_batch(start: i32, frag: usize, dim: usize) -> RecordBatch {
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
    let mut ids = Vec::with_capacity(512);
    let mut tenants = Vec::with_capacity(512);
    let mut vals = Vec::with_capacity(512 * dim);
    for i in 0..512usize {
        ids.push(start + i as i32);
        let is_target = frag == 0 && i < 24;
        tenants.push(if is_target { 77 } else { 100 + (i as i32 % 40) });
        for d in 0..dim {
            vals.push(match (is_target, d) {
                (true, 0) => -1.0,
                (true, _) => (((i * 19 + d * 7) % 41) as f32) / 100.0,
                (false, 0) => 0.5 + (((frag * 31 + i) % 50) as f32) / 50.0,
                (false, _) => ((((start as usize + i) * 37 + d * 13) % 97) as f32) / 97.0 - 0.5,
            });
        }
    }
    let vectors = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, false)),
        dim as i32,
        Arc::new(Float32Array::from(vals)),
        None,
    )
    .unwrap();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(Int32Array::from(tenants)),
            Arc::new(vectors),
        ],
    )
    .unwrap()
}

#[tokio::test]
async fn test_direct_take_post_wave1_tier2_replaces_wave1_with_exact_results() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let dim = 32usize;

    let make_batch = |start: i32, frag: usize| make_far_tenant_batch(start, frag, dim);
    let schema = make_batch(0, 0).schema();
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
    // `cold_min_probes == 0` on the filtered query below. The filter passes 24 of 2,048
    // rows, so Wave 1 probes what an unfiltered query for 2,048 / 24 times as many
    // neighbors probes. This GUARANTEES Tier 1 declines,
    // Wave 1 genuinely executes (`0 < parts <= warm_parts`) and finds < k matches, and
    // Post-Wave-1 Tier 2 alone fires (`direct_rows == 24`), discards Wave 1, and returns
    // exact flat top-10!
    let mut warm_scan = ds_tier2.scan();
    warm_scan
        .nearest("vec", &q_arr, 10 * 2048 / 24)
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
    assert!(
        parts > 0 && parts <= warm_parts,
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

    // Exercise late search across two segments after both direct-take tiers decline.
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
    // Random training can put 15 of 16 centroids per segment in Wave 1, making
    // Tier 1 choose direct take. An exact +e_0 centroid keeps automatic probing
    // at its minimum, 8 per segment for up to 100 unfiltered neighbors. k = 4 stays
    // below that when 48 of 1,024 rows pass. All tenant 77 rows route to -e_0, the
    // last partition, so only late search can return them.
    let mut centers = vec![0.0f32; 16 * dim];
    centers[0] = 1.0;
    centers[dim] = -1.0;
    for (i, center) in centers.chunks_exact_mut(dim).enumerate().skip(2) {
        center[0] = 0.8;
        center[i] = 0.6;
    }
    let centroids =
        FixedSizeListArray::try_new_from_values(Float32Array::from(centers), dim as i32).unwrap();
    let ivf_small = VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::try_with_centroids(16, Arc::new(centroids)).unwrap(),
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
        4,
        DistanceType::Cosine,
        None,
        None,
    )
    .await;
    assert_eq!(direct_rows2, 0, "both direct-take tiers must decline");
    assert!(
        parts2 > 2 * 8,
        "late search must probe beyond Wave 1 across both segments, got {parts2} probes"
    );
    assert_eq!(ann2.len(), 4);
    for (row_id, distance) in ann2 {
        assert!(RowAddress::from(row_id).row_offset() < 24);
        assert!(distance.is_finite());
    }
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
