// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[test]
fn test_compute_vector_norm_cv_dtypes_and_edge_cases() {
    use arrow_array::{Float16Array, Float64Array, Int8Array};
    use half::f16;

    // Constant norms => CV = 0.0
    let unit = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0]),
        2,
    )
    .unwrap();
    assert!(compute_vector_norm_cv(&unit) <= 1e-12);

    // Two vectors with norms 1.0 and 3.0 => mu=2.0, sigma=1.0 => CV=0.5
    let f32_skew =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0, 0.0, 3.0, 0.0]), 2)
            .unwrap();
    assert!((compute_vector_norm_cv(&f32_skew) - 0.5).abs() < 1e-12);

    // Float16, Float64, Int8 parity
    let f16_skew = FixedSizeListArray::try_new_from_values(
        Float16Array::from(vec![
            f16::from_f32(1.0),
            f16::from_f32(0.0),
            f16::from_f32(3.0),
            f16::from_f32(0.0),
        ]),
        2,
    )
    .unwrap();
    assert!((compute_vector_norm_cv(&f16_skew) - 0.5).abs() < 1e-3);

    let f64_skew =
        FixedSizeListArray::try_new_from_values(Float64Array::from(vec![1.0, 0.0, 3.0, 0.0]), 2)
            .unwrap();
    assert!((compute_vector_norm_cv(&f64_skew) - 0.5).abs() < 1e-12);

    let i8_skew =
        FixedSizeListArray::try_new_from_values(Int8Array::from(vec![10i8, 0, 30, 0]), 2).unwrap();
    assert!((compute_vector_norm_cv(&i8_skew) - 0.5).abs() < 1e-12);

    // Sliced array + NaN/Inf/null rows skipped
    let noisy = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        vec![
            Some(vec![Some(1000.0), Some(0.0)]), // excluded by slice(1, 5)
            Some(vec![Some(1.0), Some(0.0)]),
            None,
            Some(vec![Some(f32::NAN), Some(0.0)]),
            Some(vec![Some(f32::INFINITY), Some(0.0)]),
            Some(vec![Some(3.0), Some(0.0)]),
        ],
        2,
    );
    let sliced = noisy.slice(1, 5);
    assert!((compute_vector_norm_cv(&sliced) - 0.5).abs() < 1e-12);

    // < 2 valid rows and zero vectors return 0.0
    let single =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![5.0, 0.0]), 2).unwrap();
    assert_eq!(compute_vector_norm_cv(&single), 0.0);

    let zeros =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0, 0.0, 0.0, 0.0]), 2)
            .unwrap();
    assert_eq!(compute_vector_norm_cv(&zeros), 0.0);

    // Boundary check around DOT_ADAPTIVE_L2_MIN_NORM_CV (0.04):
    // norms (1 - c) and (1 + c) have mu = 1.0, sigma = c => CV = c
    let below =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.96, 0.0, 1.04, 0.0]), 2)
            .unwrap();
    assert!(compute_vector_norm_cv(&below) <= DOT_ADAPTIVE_L2_MIN_NORM_CV + 1e-6);
    assert!(!should_use_dot_adaptive_l2(compute_vector_norm_cv(&below)));

    let above = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![0.959, 0.0, 1.041, 0.0]),
        2,
    )
    .unwrap();
    assert!(should_use_dot_adaptive_l2(compute_vector_norm_cv(&above)));

    // Exact mathematical CV == 0.04 (norms 0.75 and 0.8125: mu = 0.78125, sigma = 0.03125,
    // sigma / mu = 0.04 exactly in binary floating point) must stay on shipped Dot
    // regardless of row ordering (blocked, reversed, alternating, or parallel chunked).
    let make_exact_boundary = |norms: Vec<f32>| -> FixedSizeListArray {
        let mut flat = Vec::with_capacity(norms.len() * 2);
        for n in norms {
            flat.push(n);
            flat.push(0.0);
        }
        FixedSizeListArray::try_new_from_values(Float32Array::from(flat), 2).unwrap()
    };
    let blocked = make_exact_boundary(
        std::iter::repeat_n(0.75_f32, 256)
            .chain(std::iter::repeat_n(0.8125_f32, 256))
            .collect(),
    );
    let reversed = make_exact_boundary(
        std::iter::repeat_n(0.8125_f32, 256)
            .chain(std::iter::repeat_n(0.75_f32, 256))
            .collect(),
    );
    let alternating = make_exact_boundary((0..256).flat_map(|_| [0.75_f32, 0.8125_f32]).collect());
    let parallel_blocked = make_exact_boundary(
        std::iter::repeat_n(0.75_f32, 10_000)
            .chain(std::iter::repeat_n(0.8125_f32, 10_000))
            .collect(),
    );
    let parallel_alternating =
        make_exact_boundary((0..10_000).flat_map(|_| [0.75_f32, 0.8125_f32]).collect());
    for (label, arr) in [
        ("blocked-512", &blocked),
        ("reversed-512", &reversed),
        ("alternating-512", &alternating),
        ("parallel-blocked-20k", &parallel_blocked),
        ("parallel-alternating-20k", &parallel_alternating),
    ] {
        let cv = compute_vector_norm_cv(arr);
        assert!(
            !should_use_dot_adaptive_l2(cv),
            "{label}: exact CV=0.04 (computed {cv:.17}) must stay on shipped Dot"
        );
    }
    assert!(!should_use_dot_adaptive_l2(f64::NAN));
    assert!(!should_use_dot_adaptive_l2(f64::INFINITY));
}

#[tokio::test]
async fn test_exact_cv_boundary_stays_on_shipped_dot_both_orders() {
    use crate::index::DatasetIndexExt;
    use crate::index::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::vector::bq::RQBuildParams;

    const DIM: usize = 8;
    const HALF: usize = 256;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        false,
    )]));

    for (label, alternating) in [("blocked", false), ("alternating", true)] {
        let mut flat = Vec::with_capacity(2 * HALF * DIM);
        if alternating {
            for i in 0..HALF {
                let axis = i % DIM;
                for norm in [0.75_f32, 0.8125_f32] {
                    let mut row = [0.0_f32; DIM];
                    row[axis] = norm;
                    flat.extend_from_slice(&row);
                }
            }
        } else {
            for norm in [0.75_f32, 0.8125_f32] {
                for i in 0..HALF {
                    let mut row = [0.0_f32; DIM];
                    row[i % DIM] = norm;
                    flat.extend_from_slice(&row);
                }
            }
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();

        // Standard build + streaming build must both stay on shipped Dot (no adaptive L2 metadata).
        for (mode_label, streaming_sample_rate) in [("standard", None), ("streaming", Some(4))] {
            let mut ivf_params = IvfBuildParams::new(2);
            ivf_params.sample_rate = 256;
            ivf_params.streaming_sample_rate = streaming_sample_rate;
            ivf_params.max_iters = 5;
            let params = VectorIndexParams::with_ivf_rq_params(
                MetricType::Dot,
                ivf_params,
                RQBuildParams::new(4),
            );
            ds.create_index(
                &["vector"],
                IndexType::Vector,
                Some("vec_idx".to_string()),
                &params,
                true,
            )
            .await
            .unwrap();
            let metas = ds.load_indices_by_name("vec_idx").await.unwrap();
            let idx = ds
                .open_vector_index("vector", &metas[0].uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            assert_eq!(
                index_uses_dot_l2_assignment(idx.as_ref()),
                Some(false),
                "{label}/{mode_label}: exact CV == 0.04 population must remain on shipped Dot"
            );
        }
    }
}

#[tokio::test]
async fn test_streaming_small_table_exact_probe_preserves_low_cv_dot() {
    use crate::index::DatasetIndexExt;
    use crate::index::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::vector::bq::RQBuildParams;

    // 240 rows: first 7 rows at norm 1.234375, remaining 233 rows at norm 1.0.
    // Exact population CV = 0.03917133 <= 0.04. Streaming verify-and-replay
    // accumulates exact full-sample CV across all 240 rows and must keep
    // streaming training on shipped Dot even when elevated rows sit at the front.
    const DIM: usize = 8;
    const TOTAL: usize = 240;
    const ELEVATED: usize = 7;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        false,
    )]));
    let mut flat = Vec::with_capacity(TOTAL * DIM);
    for i in 0..TOTAL {
        let mut row = [0.0_f32; DIM];
        row[i % DIM] = if i < ELEVATED { 1.234375_f32 } else { 1.0_f32 };
        flat.extend_from_slice(&row);
    }
    let fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap();
    let pop_cv = compute_vector_norm_cv(&fsl);
    assert!(
        !should_use_dot_adaptive_l2(pop_cv),
        "expected population CV <= 0.04, got {pop_cv}"
    );
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
    let dir = TempStrDir::default();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();

    let mut ivf_params = IvfBuildParams::new(2);
    ivf_params.sample_rate = 120;
    ivf_params.streaming_sample_rate = Some(4);
    ivf_params.max_iters = 5;
    let params =
        VectorIndexParams::with_ivf_rq_params(MetricType::Dot, ivf_params, RQBuildParams::new(4));
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &params,
        true,
    )
    .await
    .unwrap();
    let metas = ds.load_indices_by_name("vec_idx").await.unwrap();
    let idx = ds
        .open_vector_index("vector", &metas[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        index_uses_dot_l2_assignment(idx.as_ref()),
        Some(false),
        "streaming build on 240-row low-CV (0.0392) dataset must stay on shipped Dot"
    );
}

#[tokio::test]
async fn test_streaming_unequal_stratum_width_probe_preserves_low_cv_dot() {
    // 960 rows with norm 1.15625 on every 15th row (64 rows) and 1.0 elsewhere
    // has population CV = 0.038574 <= 0.04 (previously misclassified by a 512-row
    // unequal-width stratified probe). Full-sample streaming verification keeps
    // both standard streaming and subsampled streaming coreset builds on Dot.
    const DIM: usize = 16;
    const TOTAL: usize = 960;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        false,
    )]));
    let mut flat = Vec::with_capacity(TOTAL * DIM);
    for i in 0..TOTAL {
        // (+/- 0.25)^16 has bit-exact unit norm in f32 and 2^16 distinct
        // directions so streaming coreset training (k=260) never deduplicates
        // rows while every row's norm is bit-exact 1.15625 or 1.0.
        let coord = if i % 15 == 0 {
            0.25_f32 * 1.15625_f32
        } else {
            0.25_f32
        };
        for d in 0..DIM {
            flat.push(if ((i >> d) & 1) == 0 { coord } else { -coord });
        }
    }
    let fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap();
    let pop_cv = compute_vector_norm_cv(&fsl);
    assert!(
        (pop_cv - 0.038_574_07).abs() < 1e-6 && !should_use_dot_adaptive_l2(pop_cv),
        "expected population CV ~= 0.038574 <= 0.04, got {pop_cv}"
    );
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
    let dir = TempStrDir::default();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();

    // (a) Standard streaming path (k = 2 <= 256, complete coverage 960 rows)
    let mut ivf_stream = IvfBuildParams::new(2);
    ivf_stream.sample_rate = 480;
    ivf_stream.streaming_sample_rate = Some(32);
    ivf_stream.max_iters = 5;
    let params_stream =
        VectorIndexParams::with_ivf_rq_params(MetricType::Dot, ivf_stream, RQBuildParams::new(4));
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx_stream".to_string()),
        &params_stream,
        true,
    )
    .await
    .unwrap();
    let metas_stream = ds.load_indices_by_name("vec_idx_stream").await.unwrap();
    let idx_stream = ds
        .open_vector_index("vector", &metas_stream[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        index_uses_dot_l2_assignment(idx_stream.as_ref()),
        Some(false),
        "standard streaming build on 960-row periodic low-CV dataset must stay on Dot"
    );

    // (b) Subsampled streaming coreset path (k = 260 > 256, requested = 780 < 960)
    // accumulates exact full-sample CV = 0.038574 across the 780 sampled rows.
    let mut ivf_coreset = IvfBuildParams::new(260);
    ivf_coreset.sample_rate = 3;
    ivf_coreset.streaming_sample_rate = Some(2);
    ivf_coreset.streaming_refine_passes = 0;
    ivf_coreset.max_iters = 2;
    let params_coreset =
        VectorIndexParams::with_ivf_rq_params(MetricType::Dot, ivf_coreset, RQBuildParams::new(4));
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx_coreset".to_string()),
        &params_coreset,
        true,
    )
    .await
    .unwrap();
    let metas_coreset = ds.load_indices_by_name("vec_idx_coreset").await.unwrap();
    let idx_coreset = ds
        .open_vector_index("vector", &metas_coreset[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        index_uses_dot_l2_assignment(idx_coreset.as_ref()),
        Some(false),
        "subsampled streaming coreset build on 960-row periodic low-CV dataset must stay on Dot"
    );
}

#[tokio::test]
async fn test_streaming_complete_coverage_exact_population_cv_preserves_low_cv_dot() {
    // On 1,024 rows, verify full-sample exact CV verification keeps both
    // standard streaming (k <= 256) and streaming coreset (k > 256) on Dot for:
    //  1) One missing-embedding zero vector at row 0 + 1,023 unit vectors:
    //     population CV = 0.031265 <= 0.04.
    //  2) Alternating 0.75 / 0.8125 (and reversed 0.8125 / 0.75):
    //     population CV = 0.040000 <= 0.04.
    const DIM: usize = 16;
    const TOTAL: usize = 1_024;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        false,
    )]));

    let cases: [(&str, Vec<f32>); 3] = [
        (
            "single_zero_at_row_0",
            (0..TOTAL)
                .map(|i| if i == 0 { 0.0_f32 } else { 1.0_f32 })
                .collect(),
        ),
        (
            "alternating_0.75_0.8125",
            (0..TOTAL)
                .map(|i| if i % 2 == 0 { 0.75_f32 } else { 0.8125_f32 })
                .collect(),
        ),
        (
            "alternating_0.8125_0.75",
            (0..TOTAL)
                .map(|i| if i % 2 == 0 { 0.8125_f32 } else { 0.75_f32 })
                .collect(),
        ),
    ];

    for (label, norms) in cases {
        let mut flat = Vec::with_capacity(TOTAL * DIM);
        for (i, &norm) in norms.iter().enumerate() {
            // (+/- 0.25)^16 has bit-exact unit norm in f32 and 2^16 distinct
            // directions so every row has bit-exact norm and coreset training
            // (k=260) sees all 1,024 distinct vectors.
            let coord = 0.25_f32 * norm;
            for d in 0..DIM {
                flat.push(if ((i >> d) & 1) == 0 { coord } else { -coord });
            }
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap();
        let pop_cv = compute_vector_norm_cv(&fsl);
        assert!(
            !should_use_dot_adaptive_l2(pop_cv),
            "{label}: expected population CV <= 0.04, got {pop_cv}"
        );
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();

        // (a) Complete-coverage standard streaming (k = 2, sr = 512 -> requested = 1024 == TOTAL)
        let mut ivf_stream = IvfBuildParams::new(2);
        ivf_stream.sample_rate = 512;
        ivf_stream.streaming_sample_rate = Some(32);
        ivf_stream.max_iters = 5;
        let params_stream = VectorIndexParams::with_ivf_rq_params(
            MetricType::Dot,
            ivf_stream,
            RQBuildParams::new(4),
        );
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx_stream".to_string()),
            &params_stream,
            true,
        )
        .await
        .unwrap();
        let metas_stream = ds.load_indices_by_name("vec_idx_stream").await.unwrap();
        let idx_stream = ds
            .open_vector_index("vector", &metas_stream[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            index_uses_dot_l2_assignment(idx_stream.as_ref()),
            Some(false),
            "{label}: complete-coverage standard streaming must stay on shipped Dot"
        );

        // (b) Complete-coverage streaming coreset (k = 260, sr = 4 -> requested = 1040 >= TOTAL)
        let mut ivf_coreset = IvfBuildParams::new(260);
        ivf_coreset.sample_rate = 4;
        ivf_coreset.streaming_sample_rate = Some(2);
        ivf_coreset.streaming_refine_passes = 0;
        ivf_coreset.max_iters = 2;
        let params_coreset = VectorIndexParams::with_ivf_rq_params(
            MetricType::Dot,
            ivf_coreset,
            RQBuildParams::new(4),
        );
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx_coreset".to_string()),
            &params_coreset,
            true,
        )
        .await
        .unwrap();
        let metas_coreset = ds.load_indices_by_name("vec_idx_coreset").await.unwrap();
        let idx_coreset = ds
            .open_vector_index("vector", &metas_coreset[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            index_uses_dot_l2_assignment(idx_coreset.as_ref()),
            Some(false),
            "{label}: complete-coverage streaming coreset must stay on shipped Dot"
        );
    }
}

#[tokio::test]
async fn test_streaming_subsampled_and_hidden_block_exact_cv_decisions() {
    // Part A: 1,024-row single-zero fixture (row 0 = zero vector, remaining 1,023 =
    // unit vectors, population CV = 0.031265 <= 0.04). Every 768/780-row sample
    // has CV <= 0.036108 <= 0.04, whereas chunk 1 alone (512/520 rows with row 0)
    // has CV ~0.044 > 0.04. Verify-and-replay catches the mismatch and keeps both
    // subsampled streaming coreset (k=260, sr=3) and standard streaming (k=256, sr=3)
    // on shipped Dot while staying within single-chunk streaming memory.
    const DIM: usize = 16;
    const TOTAL: usize = 1_024;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        false,
    )]));
    let mut flat = Vec::with_capacity(TOTAL * DIM);
    for i in 0..TOTAL {
        let coord = if i == 0 { 0.0_f32 } else { 0.25_f32 };
        for d in 0..DIM {
            flat.push(if ((i >> d) & 1) == 0 { coord } else { -coord });
        }
    }
    let fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap();
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
    let dir = TempStrDir::default();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();

    async fn run_case(
        ds: &mut Dataset,
        name: &str,
        k: usize,
        sr: usize,
        ssr: usize,
        expected_l2: bool,
    ) {
        let mut ivf = IvfBuildParams::new(k);
        ivf.sample_rate = sr;
        ivf.streaming_sample_rate = Some(ssr);
        ivf.streaming_refine_passes = 0;
        ivf.max_iters = 2;
        let params =
            VectorIndexParams::with_ivf_rq_params(MetricType::Dot, ivf, RQBuildParams::new(4));
        ds.create_index(
            &["vector"],
            IndexType::Vector,
            Some(name.to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
        let metas = ds.load_indices_by_name(name).await.unwrap();
        let idx = ds
            .open_vector_index("vector", &metas[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            index_uses_dot_l2_assignment(idx.as_ref()),
            Some(expected_l2),
            "{name}: expected dot_l2={expected_l2}"
        );
    }

    run_case(&mut ds, "sub_coreset_single_zero", 260, 3, 2, false).await;
    run_case(&mut ds, "sub_stream_single_zero", 256, 3, 2, false).await;

    // Complete-coverage coreset on 1,024-row single-zero: Pass 1 speculates L2 from
    // chunk 1 (rows [0..512), CV=0.0442), verifies exact full-sample CV=0.0313 <= 0.04,
    // and replays once on Dot (2 * TOTAL rows, zero full-table extra scanner).
    let cc_rows = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut cc_ivf = IvfBuildParams::new(260);
    cc_ivf.sample_rate = 4;
    cc_ivf.streaming_sample_rate = Some(2);
    cc_ivf.streaming_refine_passes = 0;
    cc_ivf.max_iters = 2;
    let (_cc_model, cc_used_l2) = TEST_STREAMING_CORESET_ROWS_REQUESTED
        .scope(cc_rows.clone(), async {
            build_ivf_model_with_options_and_dot_policy(
                &ds,
                "vector",
                DIM,
                MetricType::Dot,
                &cc_ivf,
                None,
                lance_index::progress::noop_progress(),
                IvfTraining::IndexBuild {
                    f32_l2: F32L2Kernel::Standard,
                    dot_adaptive_l2: true,
                },
            )
            .await
        })
        .await
        .unwrap();
    assert!(
        !cc_used_l2,
        "complete-coverage single-zero must stay on Dot"
    );
    assert!(
        cc_rows.load(std::sync::atomic::Ordering::Relaxed) <= TOTAL * 2,
        "single-zero verify-and-replay must stay within 2 passes"
    );

    // Part B: Hidden contiguous high-norm block regression (N = 65,537, 64 rows at
    // norm 3.0, rest at norm 1.0 -> every 65,536-row training sample has CV >= 0.06186 > 0.04).
    // Any deterministic 512-row probe misses at least one placement (first half vs
    // second half of a 128-row stratum, or tail). Verify-and-replay inspects every
    // sampled training vector and selects L2 for EVERY block placement across both
    // standard streaming (k = 256, sr = 256) and streaming coreset (k = 260, sr = 253).
    const HIDE_N: usize = 65_537;
    const HIDE_BLOCK: usize = 64;
    for &(label, block_start) in &[
        ("stratum0_first_half", 0usize),
        ("stratum0_second_half", 64usize),
        ("tail_block", HIDE_N - HIDE_BLOCK),
    ] {
        let mut h_flat = Vec::with_capacity(HIDE_N * DIM);
        for i in 0..HIDE_N {
            let norm = if (block_start..block_start + HIDE_BLOCK).contains(&i) {
                3.0_f32
            } else {
                1.0_f32
            };
            let coord = 0.25_f32 * norm;
            for d in 0..DIM {
                h_flat.push(if ((i >> d) & 1) == 0 { coord } else { -coord });
            }
        }
        let h_fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(h_flat), DIM as i32)
            .unwrap();
        let h_batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(h_fsl)]).unwrap();
        let h_dir = TempStrDir::default();
        let h_ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(h_batch)], schema.clone()),
            h_dir.as_str(),
            None,
        )
        .await
        .unwrap();

        // Standard streaming (k = 256, sr = 256 -> 65,536 sampled rows, ssr = 64)
        let mut ivf_s = IvfBuildParams::new(256);
        ivf_s.sample_rate = 256;
        ivf_s.streaming_sample_rate = Some(64);
        ivf_s.streaming_refine_passes = 0;
        ivf_s.max_iters = 2;
        let (_ms, s_l2) = build_ivf_model_with_options_and_dot_policy(
            &h_ds,
            "vector",
            DIM,
            MetricType::Dot,
            &ivf_s,
            None,
            lance_index::progress::noop_progress(),
            IvfTraining::IndexBuild {
                f32_l2: F32L2Kernel::Standard,
                dot_adaptive_l2: true,
            },
        )
        .await
        .unwrap();
        assert!(
            s_l2,
            "{label}: standard streaming must detect 64-row norm-3 block (CV >= 0.0618) and select L2"
        );

        // Streaming coreset (k = 260, sr = 253 -> covers all 65,537 rows, ssr = 64)
        let mut ivf_c = IvfBuildParams::new(260);
        ivf_c.sample_rate = 253;
        ivf_c.streaming_sample_rate = Some(64);
        ivf_c.streaming_refine_passes = 0;
        ivf_c.max_iters = 2;
        let (_mc, c_l2) = build_ivf_model_with_options_and_dot_policy(
            &h_ds,
            "vector",
            DIM,
            MetricType::Dot,
            &ivf_c,
            None,
            lance_index::progress::noop_progress(),
            IvfTraining::IndexBuild {
                f32_l2: F32L2Kernel::Standard,
                dot_adaptive_l2: true,
            },
        )
        .await
        .unwrap();
        assert!(
            c_l2,
            "{label}: streaming coreset must detect 64-row norm-3 block (CV >= 0.0618) and select L2"
        );
    }
}

#[test]
fn test_has_non_unit_centroids_tolerances_and_zero_skip() {
    use arrow_array::{Float16Array, Float64Array, Int8Array};
    use half::f16;

    assert!(!has_non_unit_centroids(None));

    // Unit + exact zero centroid => false (zero centroid skipped)
    let unit_and_zero = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        2,
    )
    .unwrap();
    assert!(!has_non_unit_centroids(Some(&unit_and_zero)));

    // Equal-radius non-unit centroid (||c|| = 50.0) => true
    let radius_50 =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![50.0, 0.0, 0.0, 50.0]), 2)
            .unwrap();
    assert!(has_non_unit_centroids(Some(&radius_50)));

    // Float32 tolerance 1e-3
    let f32_within =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0005, 0.0]), 2).unwrap();
    assert!(!has_non_unit_centroids(Some(&f32_within)));
    let f32_outside =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.002, 0.0]), 2).unwrap();
    assert!(has_non_unit_centroids(Some(&f32_outside)));

    // Float16 tolerance 1e-2
    let f16_within = FixedSizeListArray::try_new_from_values(
        Float16Array::from(vec![f16::from_f32(1.005), f16::from_f32(0.0)]),
        2,
    )
    .unwrap();
    assert!(!has_non_unit_centroids(Some(&f16_within)));
    let f16_outside = FixedSizeListArray::try_new_from_values(
        Float16Array::from(vec![f16::from_f32(1.02), f16::from_f32(0.0)]),
        2,
    )
    .unwrap();
    assert!(has_non_unit_centroids(Some(&f16_outside)));

    // Float64 & Int8
    let f64_non_unit =
        FixedSizeListArray::try_new_from_values(Float64Array::from(vec![1.01, 0.0]), 2).unwrap();
    assert!(has_non_unit_centroids(Some(&f64_non_unit)));
    let int8_arr =
        FixedSizeListArray::try_new_from_values(Int8Array::from(vec![50i8, 0]), 2).unwrap();
    assert!(!has_non_unit_centroids(Some(&int8_arr)));
}

#[tokio::test]
async fn test_dot_adaptive_l2_training_and_validation() {
    use lance_index::vector::kmeans::KMeansAlgorithm;

    const DIM: usize = 8;
    let test_dir = TempStrDir::default();
    // High-CV bimodal norms: half norm ~1.0, half norm ~50.0 (CV ~ 0.96)
    let mut high_cv_vals = Vec::with_capacity(64 * DIM);
    for row in 0..64 {
        let scale = if row < 32 { 1.0_f32 } else { 50.0_f32 };
        for d in 0..DIM {
            high_cv_vals.push(if d == row % DIM { scale } else { 0.01 * scale });
        }
    }
    let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(high_cv_vals), DIM as i32)
        .unwrap();
    let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
        "vector",
        fsl.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        test_dir.as_str(),
        None,
    )
    .await
    .unwrap();

    let params = IvfBuildParams {
        num_partitions: Some(4),
        sample_rate: 16,
        max_iters: 10,
        ..Default::default()
    };

    // 1. Standalone public API remains unit-norm Dot even on high-CV data.
    let standalone = build_ivf_model(
        &dataset,
        "vector",
        DIM,
        MetricType::Dot,
        &params,
        None,
        lance_index::progress::noop_progress(),
    )
    .await
    .unwrap();
    assert!(!has_non_unit_centroids(standalone.centroids_array()));

    // 2. Adaptive IndexBuild switches high-CV Dot to L2 and returns dot_l2_used=true.
    let (adaptive, used_l2) = build_ivf_model_with_options_and_dot_policy(
        &dataset,
        "vector",
        DIM,
        MetricType::Dot,
        &params,
        None,
        lance_index::progress::noop_progress(),
        IvfTraining::IndexBuild {
            f32_l2: F32L2Kernel::Standard,
            dot_adaptive_l2: true,
        },
    )
    .await
    .unwrap();
    assert!(used_l2);
    assert!(has_non_unit_centroids(adaptive.centroids_array()));

    // 3. EMeans still rejected for Dot even when dot_adaptive_l2=true and norm_cv > 0.04.
    let mut emeans_params = params.clone();
    emeans_params.kmeans_algorithm = KMeansAlgorithm::EMeans(Default::default());
    let err = build_ivf_model_with_options_and_dot_policy(
        &dataset,
        "vector",
        DIM,
        MetricType::Dot,
        &emeans_params,
        None,
        lance_index::progress::noop_progress(),
        IvfTraining::IndexBuild {
            f32_l2: F32L2Kernel::Standard,
            dot_adaptive_l2: true,
        },
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("EMeans") || err.to_string().contains("dot"),
        "{err}"
    );

    // 4. Streaming non-coreset (k <= 256) reuses Step-1 chunk and switches to L2.
    let mut stream_params = params.clone();
    stream_params.streaming_sample_rate = Some(8);
    let (stream_model, stream_used_l2) = build_ivf_model_with_options_and_dot_policy(
        &dataset,
        "vector",
        DIM,
        MetricType::Dot,
        &stream_params,
        None,
        lance_index::progress::noop_progress(),
        IvfTraining::IndexBuild {
            f32_l2: F32L2Kernel::Standard,
            dot_adaptive_l2: true,
        },
    )
    .await
    .unwrap();
    assert!(stream_used_l2);
    assert!(has_non_unit_centroids(stream_model.centroids_array()));
}

#[tokio::test]
async fn test_streaming_coreset_dot_adaptive_l2_high_and_low_cv() {
    const DIM: usize = 8;
    const K: usize = 260;
    const N: usize = 1040; // K * 4

    let build_ds = |uri: &str, high_cv: bool, nullable_first_chunk: bool| {
        let uri = uri.to_owned();
        async move {
            let mut rows = Vec::with_capacity(N);
            for row in 0..N {
                if nullable_first_chunk && row < K * 2 {
                    rows.push(None);
                    continue;
                }
                let norm = if high_cv {
                    if row % 2 == 0 { 1.0_f32 } else { 40.0_f32 }
                } else {
                    1.0_f32
                };
                let angle = (row as f32) * 0.037;
                let mut v = vec![0.0_f32; DIM];
                v[row % DIM] = angle.cos();
                v[(row + 1) % DIM] = angle.sin();
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                for x in &mut v {
                    *x = *x / n * norm;
                }
                rows.push(Some(v.into_iter().map(Some).collect::<Vec<_>>()));
            }
            let fsl =
                FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(rows, DIM as i32);
            let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
                "vector",
                fsl.data_type().clone(),
                nullable_first_chunk,
            )]));
            let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &uri,
                None,
            )
            .await
            .unwrap()
        }
    };

    let params = IvfBuildParams {
        num_partitions: Some(K),
        sample_rate: 4,
        streaming_sample_rate: Some(2),
        max_iters: 5,
        ..Default::default()
    };

    // High-CV streaming coreset (k > 256) selects L2 policy
    let dir_hi = TempStrDir::default();
    let ds_hi = build_ds(dir_hi.as_str(), true, false).await;
    let (model_hi, used_l2_hi) = build_ivf_model_with_options_and_dot_policy(
        &ds_hi,
        "vector",
        DIM,
        MetricType::Dot,
        &params,
        None,
        lance_index::progress::noop_progress(),
        IvfTraining::IndexBuild {
            f32_l2: F32L2Kernel::Standard,
            dot_adaptive_l2: true,
        },
    )
    .await
    .unwrap();
    assert!(used_l2_hi);
    assert_eq!(model_hi.num_partitions(), K);
    assert!(has_non_unit_centroids(model_hi.centroids_array()));

    // Low-CV streaming coreset (k > 256) stays on Dot policy (dot_l2_used == false)
    let dir_lo = TempStrDir::default();
    let ds_lo = build_ds(dir_lo.as_str(), false, false).await;
    let (model_lo, used_l2_lo) = build_ivf_model_with_options_and_dot_policy(
        &ds_lo,
        "vector",
        DIM,
        MetricType::Dot,
        &params,
        None,
        lance_index::progress::noop_progress(),
        IvfTraining::IndexBuild {
            f32_l2: F32L2Kernel::Standard,
            dot_adaptive_l2: true,
        },
    )
    .await
    .unwrap();
    assert!(!used_l2_lo);
    assert_eq!(model_lo.num_partitions(), K);

    // Null-heavy Step 1 (< 2 valid rows) carries over cleanly to Step 2
    let dir_null = TempStrDir::default();
    let ds_null = build_ds(dir_null.as_str(), true, true).await;
    let null_params = IvfBuildParams {
        num_partitions: Some(K),
        sample_rate: 4,
        streaming_sample_rate: Some(1),
        max_iters: 5,
        ..Default::default()
    };
    let (model_null, used_l2_null) = build_ivf_model_with_options_and_dot_policy(
        &ds_null,
        "vector",
        DIM,
        MetricType::Dot,
        &null_params,
        None,
        lance_index::progress::noop_progress(),
        IvfTraining::IndexBuild {
            f32_l2: F32L2Kernel::Standard,
            dot_adaptive_l2: true,
        },
    )
    .await
    .unwrap();
    assert!(used_l2_null);
    assert_eq!(model_null.num_partitions(), K);
}

#[tokio::test]
async fn test_streaming_coreset_ordered_datasets_and_io_budget() {
    const DIM: usize = 8;
    const K: usize = 260;
    const N: usize = 1040; // K * 4, two streaming steps of 520 rows

    let write_ordered = |uri: &str, norms: Vec<f32>, nullable: bool| {
        let uri = uri.to_owned();
        async move {
            let n_rows = norms.len();
            let mut vals = Vec::with_capacity(n_rows * DIM);
            for (row, norm) in norms.into_iter().enumerate() {
                let angle = (row as f32) * 0.037;
                let mut v = [0.0_f32; DIM];
                v[row % DIM] = angle.cos();
                v[(row + 1) % DIM] = angle.sin();
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                for x in v {
                    vals.push(x / n * norm);
                }
            }
            let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), DIM as i32)
                .unwrap();
            let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
                "vector",
                fsl.data_type().clone(),
                nullable,
            )]));
            let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &uri,
                None,
            )
            .await
            .unwrap()
        }
    };

    let params = IvfBuildParams {
        num_partitions: Some(K),
        sample_rate: 4,
        streaming_sample_rate: Some(2),
        streaming_refine_passes: 0,
        max_iters: 5,
        ..Default::default()
    };

    let max_centroid_norm = |centroids: Option<&FixedSizeListArray>| -> f64 {
        let fsl = centroids.expect("centroids present");
        let vals = fsl.values().as_primitive::<Float32Type>().values();
        vals.as_chunks::<DIM>()
            .0
            .iter()
            .map(|c| {
                c.iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(0.0_f64, f64::max)
    };

    // 1. Fixed-range ordered low-CV dataset: first 520 rows alternate 0.95/1.05
    // (first-half CV=0.05 > 0.04), second 520 rows are unit norm 1.0
    // (full-sample CV=0.03536 <= 0.04) -> MUST stay Dot with ZERO extra reads!
    let ordered_low_norms: Vec<f32> = (0..N)
        .map(|i| {
            if i < N / 2 {
                if i % 2 == 0 { 0.95 } else { 1.05 }
            } else {
                1.0
            }
        })
        .collect();
    let dir_low = TempStrDir::default();
    let _ = write_ordered(dir_low.as_str(), ordered_low_norms, false).await;
    // Measure baseline non-adaptive read_bytes and row count for exact I/O comparison.
    let ds_low_base = Dataset::open(dir_low.as_str()).await.unwrap();
    let _ = ds_low_base
        .table_state
        .storage
        .as_ref()
        .io_stats_incremental();
    let base_rows_slot = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let _ = TEST_STREAMING_CORESET_ROWS_REQUESTED
        .scope(base_rows_slot.clone(), async {
            build_ivf_model_with_options_and_dot_policy(
                &ds_low_base,
                "vector",
                DIM,
                MetricType::Dot,
                &params,
                None,
                lance_index::progress::noop_progress(),
                IvfTraining::IndexBuild {
                    f32_l2: F32L2Kernel::Standard,
                    dot_adaptive_l2: false,
                },
            )
            .await
        })
        .await
        .unwrap();
    let base_io = ds_low_base
        .table_state
        .storage
        .as_ref()
        .io_stats_incremental();
    assert_eq!(base_rows_slot.load(std::sync::atomic::Ordering::Relaxed), N);

    let ds_low_adapt = Dataset::open(dir_low.as_str()).await.unwrap();
    let _ = ds_low_adapt
        .table_state
        .storage
        .as_ref()
        .io_stats_incremental();
    let low_rows_slot = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (model_low, used_l2_low) = TEST_STREAMING_CORESET_ROWS_REQUESTED
        .scope(low_rows_slot.clone(), async {
            build_ivf_model_with_options_and_dot_policy(
                &ds_low_adapt,
                "vector",
                DIM,
                MetricType::Dot,
                &params,
                None,
                lance_index::progress::noop_progress(),
                IvfTraining::IndexBuild {
                    f32_l2: F32L2Kernel::Standard,
                    dot_adaptive_l2: true,
                },
            )
            .await
        })
        .await
        .unwrap();
    let adapt_io = ds_low_adapt
        .table_state
        .storage
        .as_ref()
        .io_stats_incremental();
    assert!(
        !used_l2_low,
        "ordered dataset with full-sample CV=0.03536 must stay on Dot"
    );
    assert_eq!(
        low_rows_slot.load(std::sync::atomic::Ordering::Relaxed),
        N * 2,
        "non-stationary ordered half (Chunk-1 CV=0.05 vs full CV=0.0354) replays once ({} rows)",
        N * 2
    );
    assert!(
        adapt_io.read_bytes <= base_io.read_bytes.saturating_mul(2).saturating_add(65_536),
        "adaptive streaming coreset read_bytes ({}) must stay within 2-pass replay bound ({})",
        adapt_io.read_bytes,
        base_io.read_bytes
    );

    // Regression for unequal step sizes (N=32768, K=512, sample_rate=64,
    // streaming_sample_rate=9): ordered low-CV and 2048-row norm-1.1 tail drift
    // both stay on Dot without endpoint bias.
    const UNEQ_N: usize = 32_768;
    const UNEQ_K: usize = 512;

    let uneq_low_norms: Vec<f32> = (0..UNEQ_N)
        .map(|i| {
            if i < UNEQ_N / 2 {
                if i % 2 == 0 { 0.95 } else { 1.05 }
            } else {
                1.0
            }
        })
        .collect();
    let dir_uneq = TempStrDir::default();
    let ds_uneq = write_ordered(dir_uneq.as_str(), uneq_low_norms, false).await;
    let uneq_params = IvfBuildParams {
        num_partitions: Some(UNEQ_K),
        sample_rate: 64,
        streaming_sample_rate: Some(9),
        streaming_refine_passes: 0,
        max_iters: 2,
        ..Default::default()
    };
    let uneq_rows_slot = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (model_uneq, used_l2_uneq) = TEST_STREAMING_CORESET_ROWS_REQUESTED
        .scope(uneq_rows_slot.clone(), async {
            build_ivf_model_with_options_and_dot_policy(
                &ds_uneq,
                "vector",
                DIM,
                MetricType::Dot,
                &uneq_params,
                None,
                lance_index::progress::noop_progress(),
                IvfTraining::IndexBuild {
                    f32_l2: F32L2Kernel::Standard,
                    dot_adaptive_l2: true,
                },
            )
            .await
        })
        .await
        .unwrap();
    assert!(
        !used_l2_uneq,
        "unequal-step ordered low-CV (N=32768, K=512, sr=64, ssr=9) must stay on Dot"
    );
    assert_eq!(
        uneq_rows_slot.load(std::sync::atomic::Ordering::Relaxed),
        UNEQ_N * 2
    );
    assert!(
        max_centroid_norm(model_uneq.centroids_array()) <= 1.0 + 1e-3,
        "unequal-step DotMetricPolicy centroids must stay in unit ball, got {}",
        max_centroid_norm(model_uneq.centroids_array())
    );

    // Regression for modest appended tail drift (last 2048 rows at norm 1.1,
    // remaining 30720 rows at norm 1.0 -> full-sample CV=0.02406 <= 0.04):
    // Step 1 must NOT exhibit endpoint bias (Step 1 CV=0.03266 <= 0.04 -> stays Dot).
    let tail_drift_norms: Vec<f32> = (0..UNEQ_N)
        .map(|i| if i < UNEQ_N - 2048 { 1.0 } else { 1.1 })
        .collect();
    let dir_tail = TempStrDir::default();
    let ds_tail = write_ordered(dir_tail.as_str(), tail_drift_norms, false).await;
    let tail_rows_slot = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (model_tail, used_l2_tail) = TEST_STREAMING_CORESET_ROWS_REQUESTED
        .scope(tail_rows_slot.clone(), async {
            build_ivf_model_with_options_and_dot_policy(
                &ds_tail,
                "vector",
                DIM,
                MetricType::Dot,
                &uneq_params,
                None,
                lance_index::progress::noop_progress(),
                IvfTraining::IndexBuild {
                    f32_l2: F32L2Kernel::Standard,
                    dot_adaptive_l2: true,
                },
            )
            .await
        })
        .await
        .unwrap();
    assert!(
        !used_l2_tail,
        "modest tail drift (last 2048 rows at 1.1, full CV=0.02406) must stay on Dot"
    );
    assert_eq!(
        tail_rows_slot.load(std::sync::atomic::Ordering::Relaxed),
        UNEQ_N
    );
    assert!(
        max_centroid_norm(model_tail.centroids_array()) <= 1.0 + 1e-3,
        "tail-drift DotMetricPolicy centroids must stay in unit ball, got {}",
        max_centroid_norm(model_tail.centroids_array())
    );

    // Regression for small appended high-CV tail (last 512 rows of 32,768 at
    // norm 1.5, full CV=0.06153 > 0.04) -> MUST switch to L2.
    let small_hi_tail_norms: Vec<f32> = (0..UNEQ_N)
        .map(|i| if i < UNEQ_N - 512 { 1.0 } else { 1.5 })
        .collect();
    let dir_small_hi = TempStrDir::default();
    let ds_small_hi = write_ordered(dir_small_hi.as_str(), small_hi_tail_norms, false).await;
    let small_hi_rows_slot = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (model_small_hi, used_l2_small_hi) = TEST_STREAMING_CORESET_ROWS_REQUESTED
        .scope(small_hi_rows_slot.clone(), async {
            build_ivf_model_with_options_and_dot_policy(
                &ds_small_hi,
                "vector",
                DIM,
                MetricType::Dot,
                &uneq_params,
                None,
                lance_index::progress::noop_progress(),
                IvfTraining::IndexBuild {
                    f32_l2: F32L2Kernel::Standard,
                    dot_adaptive_l2: true,
                },
            )
            .await
        })
        .await
        .unwrap();
    assert!(
        used_l2_small_hi,
        "last 512 rows at norm 1.5 (full CV=0.06153) must switch to L2"
    );
    assert_eq!(
        small_hi_rows_slot.load(std::sync::atomic::Ordering::Relaxed),
        UNEQ_N * 2
    );
    assert!(
        max_centroid_norm(model_small_hi.centroids_array()) > 1.05,
        "L2MetricPolicy must preserve 1.5 norm scale on tail, got {}",
        max_centroid_norm(model_small_hi.centroids_array())
    );

    // Regression against midpoint aliasing (rows [31744, 32000) of 32,768 at
    // norm 1.25, full CV=0.02197 <= 0.04) -> MUST stay on Dot.
    let localized_bump_norms: Vec<f32> = (0..UNEQ_N)
        .map(|i| {
            if (31_744..32_000).contains(&i) {
                1.25
            } else {
                1.0
            }
        })
        .collect();
    let dir_bump = TempStrDir::default();
    let ds_bump = write_ordered(dir_bump.as_str(), localized_bump_norms, false).await;
    let bump_rows_slot = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (model_bump, used_l2_bump) = TEST_STREAMING_CORESET_ROWS_REQUESTED
        .scope(bump_rows_slot.clone(), async {
            build_ivf_model_with_options_and_dot_policy(
                &ds_bump,
                "vector",
                DIM,
                MetricType::Dot,
                &uneq_params,
                None,
                lance_index::progress::noop_progress(),
                IvfTraining::IndexBuild {
                    f32_l2: F32L2Kernel::Standard,
                    dot_adaptive_l2: true,
                },
            )
            .await
        })
        .await
        .unwrap();
    assert!(
        !used_l2_bump,
        "localized 256-row norm-1.25 block [31744, 32000) (full CV=0.02197) must stay on Dot"
    );
    assert_eq!(
        bump_rows_slot.load(std::sync::atomic::Ordering::Relaxed),
        UNEQ_N
    );
    assert!(
        max_centroid_norm(model_bump.centroids_array()) <= 1.0 + 1e-3,
        "localized-bump DotMetricPolicy centroids must stay in unit ball, got {}",
        max_centroid_norm(model_bump.centroids_array())
    );

    // Regression for no cutoff discontinuity across 8,191 vs 8,192 rows
    // (K=512, sample_rate=64, streaming_sample_rate=9, 7,680 unit-norm rows
    // followed by 511 or 512 norm-1.1 rows -> full CV 0.02404 / 0.02406 <= 0.04).
    // Both must stay on Dot with zero extra rows AND bounded physical read_bytes
    // (< 2x baseline, verifying Step-1 8-stratum + sequential-complement I/O).
    for &(rows, tail_rows) in &[(8_191usize, 511usize), (8_192usize, 512usize)] {
        let norms: Vec<f32> = (0..rows)
            .map(|i| if i < rows - tail_rows { 1.0 } else { 1.1 })
            .collect();
        let dir_edge = TempStrDir::default();
        let _ = write_ordered(dir_edge.as_str(), norms, false).await;

        let ds_edge_base = Dataset::open(dir_edge.as_str()).await.unwrap();
        let _ = ds_edge_base
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();
        let _ = build_ivf_model_with_options_and_dot_policy(
            &ds_edge_base,
            "vector",
            DIM,
            MetricType::Dot,
            &uneq_params,
            None,
            lance_index::progress::noop_progress(),
            IvfTraining::IndexBuild {
                f32_l2: F32L2Kernel::Standard,
                dot_adaptive_l2: false,
            },
        )
        .await
        .unwrap();
        let edge_base_io = ds_edge_base
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();

        let ds_edge_adapt = Dataset::open(dir_edge.as_str()).await.unwrap();
        let _ = ds_edge_adapt
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();
        let edge_rows_slot = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (model_edge, used_l2_edge) = TEST_STREAMING_CORESET_ROWS_REQUESTED
            .scope(edge_rows_slot.clone(), async {
                build_ivf_model_with_options_and_dot_policy(
                    &ds_edge_adapt,
                    "vector",
                    DIM,
                    MetricType::Dot,
                    &uneq_params,
                    None,
                    lance_index::progress::noop_progress(),
                    IvfTraining::IndexBuild {
                        f32_l2: F32L2Kernel::Standard,
                        dot_adaptive_l2: true,
                    },
                )
                .await
            })
            .await
            .unwrap();
        let edge_adapt_io = ds_edge_adapt
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();
        assert!(
            !used_l2_edge,
            "rows={rows} (7680 unit + {tail_rows} norm-1.1, full CV~0.024) must stay on Dot"
        );
        assert_eq!(
            edge_rows_slot.load(std::sync::atomic::Ordering::Relaxed),
            rows
        );
        assert!(
            edge_adapt_io.read_bytes < edge_base_io.read_bytes.saturating_mul(2),
            "rows={rows} adaptive read_bytes ({}) must stay below 2x baseline ({})",
            edge_adapt_io.read_bytes,
            edge_base_io.read_bytes
        );
        assert!(
            max_centroid_norm(model_edge.centroids_array()) <= 1.0 + 1e-3,
            "rows={rows} DotMetricPolicy centroids must stay in unit ball, got {}",
            max_centroid_norm(model_edge.centroids_array())
        );
    }
    // Upstream streaming coreset DotMetricPolicy unit-normalizes local coreset
    // centroids and merges them by convex weighted averaging, so every centroid
    // norm stays <= 1.0 (never preserving raw scale).
    assert!(
        max_centroid_norm(model_low.centroids_array()) <= 1.0 + 1e-3,
        "DotMetricPolicy centroids must remain within unit ball, got max norm {}",
        max_centroid_norm(model_low.centroids_array())
    );

    // 2. Fixed-range ordered high-CV dataset: first 520 rows norm 1.0 (first-half CV=0.0),
    // second 520 rows norm 40.0 (full-sample CV=0.9512 > 0.04) -> MUST switch to L2
    // with ZERO extra reads!
    let ordered_hi_norms: Vec<f32> = (0..N).map(|i| if i < N / 2 { 1.0 } else { 40.0 }).collect();
    let dir_hi = TempStrDir::default();
    let ds_hi = write_ordered(dir_hi.as_str(), ordered_hi_norms, false).await;
    let hi_rows_slot = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (model_hi, used_l2_hi) = TEST_STREAMING_CORESET_ROWS_REQUESTED
        .scope(hi_rows_slot.clone(), async {
            build_ivf_model_with_options_and_dot_policy(
                &ds_hi,
                "vector",
                DIM,
                MetricType::Dot,
                &params,
                None,
                lance_index::progress::noop_progress(),
                IvfTraining::IndexBuild {
                    f32_l2: F32L2Kernel::Standard,
                    dot_adaptive_l2: true,
                },
            )
            .await
        })
        .await
        .unwrap();
    assert!(
        used_l2_hi,
        "ordered dataset with full-sample CV=0.9512 must switch to L2"
    );
    assert_eq!(
        hi_rows_slot.load(std::sync::atomic::Ordering::Relaxed),
        N * 2,
        "non-stationary ordered high-CV half replays once ({} rows)",
        N * 2
    );
    assert!(has_non_unit_centroids(model_hi.centroids_array()));
    assert!(
        max_centroid_norm(model_hi.centroids_array()) > 20.0,
        "L2MetricPolicy must preserve 40.0 norm scale, got max norm {}",
        max_centroid_norm(model_hi.centroids_array())
    );

    // 2b. Nullable FSL ordered high-CV & low-CV regressions (N=4096, K=512,
    // sample_rate=8, streaming_sample_rate=1): midpoint CV probe detects full-table
    // norm distribution regardless of ordered half layout.
    const FB_K: usize = 512;
    const FB_N: usize = 4096;
    let fb_params = IvfBuildParams {
        num_partitions: Some(FB_K),
        sample_rate: 8,
        streaming_sample_rate: Some(1),
        streaming_refine_passes: 0,
        max_iters: 3,
        ..Default::default()
    };
    let fb_hi_norms: Vec<f32> = (0..FB_N)
        .map(|i| if i < FB_N / 2 { 1.0 } else { 40.0 })
        .collect();
    let dir_fb_hi = TempStrDir::default();
    let ds_fb_hi = write_ordered(dir_fb_hi.as_str(), fb_hi_norms, true).await;
    let fb_hi_rows_slot = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (model_fb_hi, used_l2_fb_hi) = TEST_STREAMING_CORESET_ROWS_REQUESTED
        .scope(fb_hi_rows_slot.clone(), async {
            build_ivf_model_with_options_and_dot_policy(
                &ds_fb_hi,
                "vector",
                DIM,
                MetricType::Dot,
                &fb_params,
                None,
                lance_index::progress::noop_progress(),
                IvfTraining::IndexBuild {
                    f32_l2: F32L2Kernel::Standard,
                    dot_adaptive_l2: true,
                },
            )
            .await
        })
        .await
        .unwrap();
    assert!(
        used_l2_fb_hi,
        "nullable ordered high-CV (CV=0.9512) must switch to L2"
    );
    assert!(
        fb_hi_rows_slot.load(std::sync::atomic::Ordering::Relaxed) <= FB_N * 2,
        "nullable ordered high-CV verify-and-replay must stay within 2 passes"
    );
    assert!(
        max_centroid_norm(model_fb_hi.centroids_array()) > 20.0,
        "fallback L2MetricPolicy must preserve 40.0 norm scale, got {}",
        max_centroid_norm(model_fb_hi.centroids_array())
    );

    let fb_low_norms: Vec<f32> = (0..FB_N)
        .map(|i| {
            if i < FB_N / 2 {
                if i % 2 == 0 { 0.95 } else { 1.05 }
            } else {
                1.0
            }
        })
        .collect();
    let dir_fb_low = TempStrDir::default();
    let ds_fb_low = write_ordered(dir_fb_low.as_str(), fb_low_norms, true).await;
    let fb_low_rows_slot = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (model_fb_low, used_l2_fb_low) = TEST_STREAMING_CORESET_ROWS_REQUESTED
        .scope(fb_low_rows_slot.clone(), async {
            build_ivf_model_with_options_and_dot_policy(
                &ds_fb_low,
                "vector",
                DIM,
                MetricType::Dot,
                &fb_params,
                None,
                lance_index::progress::noop_progress(),
                IvfTraining::IndexBuild {
                    f32_l2: F32L2Kernel::Standard,
                    dot_adaptive_l2: true,
                },
            )
            .await
        })
        .await
        .unwrap();
    assert!(
        !used_l2_fb_low,
        "nullable ordered low-CV (CV=0.03536) must stay on Dot"
    );
    assert!(
        fb_low_rows_slot.load(std::sync::atomic::Ordering::Relaxed) <= FB_N * 2,
        "nullable ordered low-CV verify-and-replay must stay within 2 passes"
    );
    assert!(
        max_centroid_norm(model_fb_low.centroids_array()) <= 1.05 + 1e-3,
        "fallback DotMetricPolicy centroids must stay bounded by input low-CV scale <= 1.05, got {}",
        max_centroid_norm(model_fb_low.centroids_array())
    );

    // 3. Genuinely null-bearing sparse nullable fixture (N=32,768, K=260,
    // first 32,384 rows NULL, ONLY last 384 rows populated):
    // Verify bounded probe I/O (no extra full-selection refill scan), exact
    // row-counter accounting (<= base_rows + 512), physical read_bytes < 2x
    // baseline, and correct high-CV -> L2 vs low-CV -> Dot classification.
    let write_sparse_nullable = |uri: &str, high_cv_tail: bool| {
        let uri = uri.to_string();
        async move {
            const POPULATED: usize = 384;
            let start_valid = UNEQ_N - POPULATED;
            let mut vals = Vec::with_capacity(UNEQ_N * DIM);
            let mut valid = Vec::with_capacity(UNEQ_N);
            for i in 0..UNEQ_N {
                let is_valid = i >= start_valid;
                valid.push(is_valid);
                if !is_valid {
                    vals.extend(std::iter::repeat_n(0.0_f32, DIM));
                } else {
                    let norm = if high_cv_tail && i >= start_valid + POPULATED / 2 {
                        10.0_f32
                    } else {
                        1.0_f32
                    };
                    let angle = (i as f32) * 0.137;
                    let mut v = [0.0_f32; DIM];
                    v[i % DIM] = angle.cos();
                    v[(i + 1) % DIM] = angle.sin();
                    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                    for x in v {
                        vals.push(x / n * norm);
                    }
                }
            }
            let field = Arc::new(Field::new("item", DataType::Float32, true));
            let fsl = FixedSizeListArray::try_new(
                field,
                DIM as i32,
                Arc::new(Float32Array::from(vals)),
                Some(arrow_buffer::NullBuffer::from(valid)),
            )
            .unwrap();
            let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
                "vector",
                fsl.data_type().clone(),
                true,
            )]));
            let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &uri,
                None,
            )
            .await
            .unwrap()
        }
    };
    let sparse_params = IvfBuildParams {
        num_partitions: Some(K),
        sample_rate: 16,
        streaming_sample_rate: Some(4),
        streaming_refine_passes: 0,
        max_iters: 2,
        ..Default::default()
    };
    for &(high_cv_tail, expect_l2) in &[(true, true), (false, false)] {
        let dir_sparse = TempStrDir::default();
        let _ = write_sparse_nullable(dir_sparse.as_str(), high_cv_tail).await;

        let ds_sp_base = Dataset::open(dir_sparse.as_str()).await.unwrap();
        let _ = ds_sp_base
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();
        let sp_base_rows = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let _ = TEST_STREAMING_CORESET_ROWS_REQUESTED
            .scope(sp_base_rows.clone(), async {
                build_ivf_model_with_options_and_dot_policy(
                    &ds_sp_base,
                    "vector",
                    DIM,
                    MetricType::Dot,
                    &sparse_params,
                    None,
                    lance_index::progress::noop_progress(),
                    IvfTraining::IndexBuild {
                        f32_l2: F32L2Kernel::Standard,
                        dot_adaptive_l2: false,
                    },
                )
                .await
            })
            .await
            .unwrap();
        let sp_base_io = ds_sp_base
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();

        let ds_sp_adapt = Dataset::open(dir_sparse.as_str()).await.unwrap();
        let _ = ds_sp_adapt
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();
        let sp_adapt_rows = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (sp_model, sp_used_l2) = TEST_STREAMING_CORESET_ROWS_REQUESTED
            .scope(sp_adapt_rows.clone(), async {
                build_ivf_model_with_options_and_dot_policy(
                    &ds_sp_adapt,
                    "vector",
                    DIM,
                    MetricType::Dot,
                    &sparse_params,
                    None,
                    lance_index::progress::noop_progress(),
                    IvfTraining::IndexBuild {
                        f32_l2: F32L2Kernel::Standard,
                        dot_adaptive_l2: true,
                    },
                )
                .await
            })
            .await
            .unwrap();
        let sp_adapt_io = ds_sp_adapt
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();

        assert_eq!(
            sp_used_l2, expect_l2,
            "sparse 384/32768 nullable tail (high_cv={high_cv_tail}) expected dot_l2={expect_l2}"
        );
        let base_r = sp_base_rows.load(std::sync::atomic::Ordering::Relaxed);
        let adapt_r = sp_adapt_rows.load(std::sync::atomic::Ordering::Relaxed);
        if !expect_l2 {
            assert_eq!(
                adapt_r, base_r,
                "sparse nullable low-CV must finish in 1 pass with zero extra rows ({adapt_r} vs {base_r})"
            );
        } else {
            assert!(
                adapt_r <= base_r.saturating_mul(2),
                "sparse nullable high-CV rows ({adapt_r}) must stay within 2 passes ({})",
                base_r.saturating_mul(2)
            );
        }
        assert!(
            sp_adapt_io.read_bytes
                <= sp_base_io
                    .read_bytes
                    .saturating_mul(2)
                    .saturating_add(65_536),
            "sparse nullable adaptive read_bytes ({}) must stay within 2-pass bound ({})",
            sp_adapt_io.read_bytes,
            sp_base_io.read_bytes
        );
        if expect_l2 {
            assert!(
                max_centroid_norm(sp_model.centroids_array()) > 5.0,
                "sparse high-CV L2 centroids must preserve 10.0 scale, got {}",
                max_centroid_norm(sp_model.centroids_array())
            );
        } else {
            assert!(
                max_centroid_norm(sp_model.centroids_array()) <= 1.0 + 1e-3,
                "sparse low-CV Dot centroids must stay in unit ball, got {}",
                max_centroid_norm(sp_model.centroids_array())
            );
        }
    }

    // 4. Ultra-sparse inconclusive-probe regression (N=262,144):
    // (i) ONLY last 512 rows populated (single stratum out of 512 -> 1 valid hit), AND
    // (ii) 512 non-null NaN rows in stratum 0 + last 512 rows populated (2 non-null
    //      probe rows, only 1 finite -> probe MUST still return (None, 512)).
    // Both streaming coreset (K=260 > 256) and non-coreset streaming (K=16 <= 256)
    // must resolve the metric from already-scheduled training chunks without extra I/O,
    // preserving the 512-row probe cap.
    const ULTRA_N: usize = 262_144;
    const ULTRA_POP: usize = 512;
    let write_ultra_sparse = |uri: &str, high_cv_tail: bool, prefix_nans: bool| {
        let uri = uri.to_string();
        async move {
            let start_valid = ULTRA_N - ULTRA_POP;
            let mut vals = Vec::with_capacity(ULTRA_N * DIM);
            let mut valid = Vec::with_capacity(ULTRA_N);
            for i in 0..ULTRA_N {
                if prefix_nans && i < ULTRA_POP {
                    valid.push(true);
                    vals.push(f32::NAN);
                    vals.extend(std::iter::repeat_n(0.0_f32, DIM - 1));
                } else if i < start_valid {
                    valid.push(false);
                    vals.extend(std::iter::repeat_n(0.0_f32, DIM));
                } else {
                    valid.push(true);
                    let norm = if high_cv_tail && i >= start_valid + ULTRA_POP / 2 {
                        10.0_f32
                    } else {
                        1.0_f32
                    };
                    let angle = (i as f32) * 0.137;
                    let mut v = [0.0_f32; DIM];
                    v[i % DIM] = angle.cos();
                    v[(i + 1) % DIM] = angle.sin();
                    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                    for x in v {
                        vals.push(x / n * norm);
                    }
                }
            }
            let field = Arc::new(Field::new("item", DataType::Float32, true));
            let fsl = FixedSizeListArray::try_new(
                field,
                DIM as i32,
                Arc::new(Float32Array::from(vals)),
                Some(arrow_buffer::NullBuffer::from(valid)),
            )
            .unwrap();
            let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
                "vector",
                fsl.data_type().clone(),
                true,
            )]));
            let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &uri,
                None,
            )
            .await
            .unwrap()
        }
    };
    let ultra_small_k_params = IvfBuildParams {
        num_partitions: Some(16),
        sample_rate: 16,
        streaming_sample_rate: Some(4),
        streaming_refine_passes: 0,
        max_iters: 2,
        ..Default::default()
    };
    for &(high_cv_tail, expect_l2, prefix_nans) in &[
        (true, true, false),
        (false, false, false),
        (true, true, true),
        (false, false, true),
    ] {
        let dir_ultra = TempStrDir::default();
        let _ = write_ultra_sparse(dir_ultra.as_str(), high_cv_tail, prefix_nans).await;

        // (a) Streaming coreset path (K=260 > 256)
        let ds_u_base = Dataset::open(dir_ultra.as_str()).await.unwrap();
        let _ = ds_u_base
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();
        let u_base_rows = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let _ = TEST_STREAMING_CORESET_ROWS_REQUESTED
            .scope(u_base_rows.clone(), async {
                build_ivf_model_with_options_and_dot_policy(
                    &ds_u_base,
                    "vector",
                    DIM,
                    MetricType::Dot,
                    &sparse_params,
                    None,
                    lance_index::progress::noop_progress(),
                    IvfTraining::IndexBuild {
                        f32_l2: F32L2Kernel::Standard,
                        dot_adaptive_l2: false,
                    },
                )
                .await
            })
            .await
            .unwrap();
        let u_base_io = ds_u_base
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();

        let ds_u_adapt = Dataset::open(dir_ultra.as_str()).await.unwrap();
        let _ = ds_u_adapt
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();
        let u_adapt_rows = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (u_model, u_used_l2) = TEST_STREAMING_CORESET_ROWS_REQUESTED
            .scope(u_adapt_rows.clone(), async {
                build_ivf_model_with_options_and_dot_policy(
                    &ds_u_adapt,
                    "vector",
                    DIM,
                    MetricType::Dot,
                    &sparse_params,
                    None,
                    lance_index::progress::noop_progress(),
                    IvfTraining::IndexBuild {
                        f32_l2: F32L2Kernel::Standard,
                        dot_adaptive_l2: true,
                    },
                )
                .await
            })
            .await
            .unwrap();
        let u_adapt_io = ds_u_adapt
            .table_state
            .storage
            .as_ref()
            .io_stats_incremental();

        assert_eq!(
            u_used_l2, expect_l2,
            "ultra-sparse 512/262144 coreset (high_cv={high_cv_tail}, prefix_nans={prefix_nans}) expected dot_l2={expect_l2}"
        );
        let ub_r = u_base_rows.load(std::sync::atomic::Ordering::Relaxed);
        let ua_r = u_adapt_rows.load(std::sync::atomic::Ordering::Relaxed);
        if !expect_l2 {
            assert_eq!(
                ua_r, ub_r,
                "ultra-sparse low-CV coreset must finish in 1 pass with zero extra rows ({ua_r} vs {ub_r})"
            );
        } else {
            assert!(
                ua_r <= ub_r.saturating_mul(2),
                "ultra-sparse high-CV coreset rows ({ua_r}) must stay within 2 passes ({})",
                ub_r.saturating_mul(2)
            );
        }
        assert!(
            u_adapt_io.read_bytes
                <= u_base_io
                    .read_bytes
                    .saturating_mul(2)
                    .saturating_add(65_536),
            "ultra-sparse coreset read_bytes ({}) must stay within 2-pass bound ({})",
            u_adapt_io.read_bytes,
            u_base_io.read_bytes
        );
        if expect_l2 {
            assert!(max_centroid_norm(u_model.centroids_array()) > 5.0);
        } else {
            assert!(max_centroid_norm(u_model.centroids_array()) <= 1.0 + 1e-3);
        }

        // (b) Non-coreset streaming path (K=16 <= 256)
        let ds_u_small = Dataset::open(dir_ultra.as_str()).await.unwrap();
        let (us_model, us_used_l2) = build_ivf_model_with_options_and_dot_policy(
            &ds_u_small,
            "vector",
            DIM,
            MetricType::Dot,
            &ultra_small_k_params,
            None,
            lance_index::progress::noop_progress(),
            IvfTraining::IndexBuild {
                f32_l2: F32L2Kernel::Standard,
                dot_adaptive_l2: true,
            },
        )
        .await
        .unwrap();
        assert_eq!(
            us_used_l2, expect_l2,
            "ultra-sparse 512/262144 streaming K=16 (high_cv={high_cv_tail}, prefix_nans={prefix_nans}) expected dot_l2={expect_l2}"
        );
        if expect_l2 {
            assert!(max_centroid_norm(us_model.centroids_array()) > 5.0);
        } else {
            assert!(max_centroid_norm(us_model.centroids_array()) <= 1.0 + 1e-3);
        }
    }

    // 5. Verify sparse/empty replay compaction releases oversized pre-reserved
    // Arrow buffer capacity (e.g., 1536-dim f32 step pre-sized for 4096 rows = 24 MiB
    // holding only 0 or 5 valid rows).
    const COMPACT_DIM: usize = 1536;
    const PRE_RESERVED_BYTES: usize = 4096 * COMPACT_DIM * std::mem::size_of::<f32>();
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));

    let empty_buf = MutableBuffer::with_capacity(PRE_RESERVED_BYTES);
    let empty_child = arrow_array::make_array(
        ArrayData::builder(DataType::Float32)
            .len(0)
            .add_buffer(empty_buf.into())
            .build()
            .unwrap(),
    );
    let oversized_empty =
        FixedSizeListArray::try_new(item_field.clone(), COMPACT_DIM as i32, empty_child, None)
            .unwrap();
    assert!(oversized_empty.values().to_data().buffers()[0].capacity() >= PRE_RESERVED_BYTES);
    let compacted_empty = compact_fsl_if_sparse(oversized_empty).unwrap();
    assert_eq!(compacted_empty.len(), 0);
    assert_eq!(
        compacted_empty.values().to_data().buffers()[0].capacity(),
        0,
        "empty chunk compaction must release all pre-reserved capacity"
    );

    let live_rows = 5usize;
    let live_bytes = live_rows * COMPACT_DIM * std::mem::size_of::<f32>();
    let mut sparse_buf = MutableBuffer::with_capacity(PRE_RESERVED_BYTES);
    let sample_vals: Vec<f32> = (0..(live_rows * COMPACT_DIM))
        .map(|i| (i % 97) as f32 * 0.25)
        .collect();
    for v in &sample_vals {
        sparse_buf.extend_from_slice(&v.to_le_bytes());
    }
    let sparse_child = arrow_array::make_array(
        ArrayData::builder(DataType::Float32)
            .len(live_rows * COMPACT_DIM)
            .add_buffer(sparse_buf.into())
            .build()
            .unwrap(),
    );
    let oversized_sparse =
        FixedSizeListArray::try_new(item_field, COMPACT_DIM as i32, sparse_child, None).unwrap();
    assert!(oversized_sparse.values().to_data().buffers()[0].capacity() >= PRE_RESERVED_BYTES);
    let compacted_sparse = compact_fsl_if_sparse(oversized_sparse.clone()).unwrap();
    assert_eq!(compacted_sparse, oversized_sparse);
    let retained_cap = compacted_sparse.values().to_data().buffers()[0].capacity();
    assert!(
        retained_cap <= live_bytes.saturating_mul(2),
        "sparse chunk compaction must shrink retained capacity ({retained_cap}) to <= 2x live ({live_bytes})"
    );
}

#[tokio::test]
async fn test_resolve_reopened_dot_l2_assignment_metadata_and_bit_identical_low_cv() {
    use crate::index::DatasetIndexExt;
    use crate::index::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use crate::index::vector::builder::ExistingIndex;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::vector::bq::RQBuildParams;

    const D: usize = 8;
    let make_fsl = |norms: &[f32]| -> FixedSizeListArray {
        let mut flat = Vec::with_capacity(norms.len() * D);
        for (i, &n) in norms.iter().enumerate() {
            let mut row = [0.0_f32; D];
            row[i % D] = n;
            flat.extend_from_slice(&row);
        }
        FixedSizeListArray::try_new_from_values(Float32Array::from(flat), D as i32).unwrap()
    };

    // 1. Without opened existing segments (synthetic in-memory BuildInput):
    //    AboveUnit -> true, AllUnit & SubUnitOnly -> false (zero I/O).
    let unit_centroids = make_fsl(&[1.0; 16]);
    assert!(!resolve_reopened_dot_l2_assignment(Some(&unit_centroids), &[]).unwrap());
    let above_centroids = make_fsl(&[1.0, 50.0, 0.9, 1.0]);
    assert!(resolve_reopened_dot_l2_assignment(Some(&above_centroids), &[]).unwrap());
    let sub_unit_centroids = make_fsl(&[0.5, 1.0, 0.875, 0.9]);
    assert!(!resolve_reopened_dot_l2_assignment(Some(&sub_unit_centroids), &[]).unwrap());

    // 2. R16 Blocker #1: Low-CV streaming-coreset (k = 300 > 256) Dot training
    //    with `dot_adaptive_l2: true` MUST remain bit-identical to
    //    `dot_adaptive_l2: false` (preserving DotMetricPolicy's un-normalized
    //    SubUnitOnly centroids and writing NO metadata key on disk).
    let mut rng = SmallRng::seed_from_u64(0x6c64_2232_c02e);
    const CO_ROWS: usize = 6_000;
    const CO_DIM: usize = 16;
    let mut co_flat = Vec::with_capacity(CO_ROWS * CO_DIM);
    for _ in 0..CO_ROWS {
        let mut v = [0.0_f32; CO_DIM];
        let mut sq = 0.0_f32;
        for x in &mut v {
            let val: f32 = rng.random_range(-1.0..1.0);
            *x = val;
            sq += val * val;
        }
        let inv = sq.sqrt().max(1e-6).recip();
        for x in &v {
            co_flat.push(x * inv);
        }
    }
    let co_fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(co_flat), CO_DIM as i32)
            .unwrap();
    let co_schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        co_fsl.data_type().clone(),
        false,
    )]));
    let co_batch = RecordBatch::try_new(co_schema.clone(), vec![Arc::new(co_fsl)]).unwrap();
    let co_dir = TempStrDir::default();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(co_batch)], co_schema),
        co_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let mut co_ds = Dataset::open(co_dir.as_str()).await.unwrap();
    let mut co_params = IvfBuildParams::new(300);
    co_params.sample_rate = 16;
    co_params.streaming_sample_rate = Some(4);
    co_params.max_iters = 5;

    use crate::index::vector::ivf::dot_adaptive::{CentroidNormRegime, classify_centroid_norms};
    let (co_model, co_used_l2) = build_ivf_model_with_options_and_dot_policy(
        &co_ds,
        "vector",
        CO_DIM,
        DistanceType::Dot,
        &co_params,
        None,
        noop_progress(),
        IvfTraining::IndexBuild {
            f32_l2: F32L2Kernel::Standard,
            dot_adaptive_l2: true,
        },
    )
    .await
    .unwrap();
    assert!(!co_used_l2);
    assert_eq!(
        classify_centroid_norms(co_model.centroids_array()),
        CentroidNormRegime::SubUnitOnly,
        "low-CV streaming-coreset Dot must preserve DotMetricPolicy's un-normalized SubUnitOnly centroids without post-normalization"
    );

    // Full IVF_RQ build on the same unit-norm dataset: omits metadata key on disk
    // and resolves to false (Dot) in zero I/O on reopen.
    let index_params =
        VectorIndexParams::with_ivf_rq_params(MetricType::Dot, co_params, RQBuildParams::new(4));
    co_ds
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("co_idx".to_string()),
            &index_params,
            true,
        )
        .await
        .unwrap();
    let co_reopened = Dataset::open(co_dir.as_str()).await.unwrap();
    let metas = co_reopened.load_indices_by_name("co_idx").await.unwrap();
    assert_eq!(metas.len(), 1);
    let idx_dir = co_reopened.indices_dir().join(metas[0].uuid.to_string());
    let storage = co_reopened.table_state.storage.as_ref();
    let scheduler = ScanScheduler::new(
        Arc::new(storage.clone()),
        SchedulerConfig::max_bandwidth(storage),
    );
    for file_name in [INDEX_FILE_NAME, INDEX_AUXILIARY_FILE_NAME] {
        let fh = scheduler
            .open_file(&idx_dir.clone().join(file_name), &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();
        assert!(
            !reader
                .metadata()
                .file_schema
                .metadata
                .contains_key(IVF_DOT_L2_ASSIGNMENT_METADATA_KEY),
            "low-CV Dot {file_name} must omit {IVF_DOT_L2_ASSIGNMENT_METADATA_KEY}"
        );
    }
    let opened = co_reopened
        .open_vector_index("vector", &metas[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(index_uses_dot_l2_assignment(opened.as_ref()), Some(false));
    let source = ExistingIndex::unfiltered(opened.clone(), metas[0].results_are_row_addrs());
    assert!(
        !resolve_reopened_dot_l2_assignment(
            opened.ivf_model().centroids_array(),
            std::slice::from_ref(&source),
        )
        .unwrap(),
        "reopening a SubUnitOnly streaming-coreset Dot index must stay on Dot in zero I/O"
    );
}

fn make_collinear_pair_fsl(half: usize, norm_a: f32, norm_b: f32) -> FixedSizeListArray {
    const DIM: usize = 8;
    let mut flat = Vec::with_capacity(2 * half * DIM);
    for norm in [norm_a, norm_b] {
        for i in 0..half {
            let jitter = ((i as f32) - (half as f32 / 2.0)) * 1e-5;
            flat.extend_from_slice(&[norm, jitter, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
    }
    FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap()
}

fn make_collinear_pair_batch(
    schema: &Arc<Schema>,
    half: usize,
    norm_a: f32,
    norm_b: f32,
) -> RecordBatch {
    let fsl = make_collinear_pair_fsl(half, norm_a, norm_b);
    RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap()
}

#[tokio::test]
async fn test_reopen_and_append_sub_unit_collinear_adaptive_l2_preserves_partitions() {
    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::index::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use crate::index::vector::ivf::dot_adaptive::{CentroidNormRegime, classify_centroid_norms};
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::vector::bq::RQBuildParams;

    const DIM: usize = 8;
    const HALF: usize = 256;

    let schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        false,
    )]));
    let dir = TempStrDir::default();
    let batch0 = make_collinear_pair_batch(&schema, HALF, 0.875, 1.0);
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch0)], schema.clone()),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();

    // Fresh build with two collinear clusters at norms 0.875 and 1.0 (CV = 0.0667 > 0.04):
    // must select L2 and separate the two clusters cleanly into [256, 256].
    let ivf_params = IvfBuildParams {
        num_partitions: Some(2),
        sample_rate: 256,
        max_iters: 20,
        ..Default::default()
    };
    let rq_params = RQBuildParams::new(4);
    let index_params =
        VectorIndexParams::with_ivf_rq_params(MetricType::Dot, ivf_params, rq_params);
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &index_params,
        true,
    )
    .await
    .unwrap();

    let indices_before = ds.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(indices_before.len(), 1);
    let idx_before = ds
        .open_vector_index("vector", &indices_before[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let centroids = idx_before.ivf_model().centroids.clone().unwrap();
    assert_eq!(
        classify_centroid_norms(Some(&centroids)),
        CentroidNormRegime::SubUnitOnly,
        "expected SubUnitOnly centroids"
    );
    assert_eq!(
        index_uses_dot_l2_assignment(idx_before.as_ref()),
        Some(true),
        "adaptive-L2 IVF_RQ segment must persist {IVF_DOT_L2_ASSIGNMENT_METADATA_KEY}"
    );
    let mut initial_sizes: Vec<usize> = (0..2).map(|p| idx_before.partition_size(p)).collect();
    initial_sizes.sort_unstable();
    assert_eq!(initial_sizes, vec![HALF, HALF]);

    // Reopen dataset from disk, verify resolve_reopened_dot_l2_assignment stays true,
    // append another [256, 256] batch, and optimize via append (reopened delta path).
    let mut reopened = Dataset::open(dir.as_str()).await.unwrap();
    let reopened_idx = reopened
        .open_vector_index("vector", &indices_before[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let reopened_source = crate::index::vector::builder::ExistingIndex::unfiltered(
        reopened_idx,
        indices_before[0].results_are_row_addrs(),
    );
    assert!(
        resolve_reopened_dot_l2_assignment(
            Some(&centroids),
            std::slice::from_ref(&reopened_source),
        )
        .unwrap(),
        "reopened sub-unit collinear adaptive L2 centroids ({{0.875, 1.0}}) must stay on L2"
    );
    let batch1 = make_collinear_pair_batch(&schema, HALF, 0.875, 1.0);
    reopened
        .append(
            RecordBatchIterator::new(vec![Ok(batch1)], schema.clone()),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    reopened
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let indices_after = reopened.load_indices_by_name("vec_idx").await.unwrap();
    assert!(
        !indices_after.is_empty(),
        "expected indexed segments after append optimize"
    );
    let mut total_sizes = [0usize; 2];
    for meta in &indices_after {
        let seg = reopened
            .open_vector_index("vector", &meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let mut seg_sizes: Vec<usize> = (0..2).map(|p| seg.partition_size(p)).collect();
        for (p, &cnt) in seg_sizes.iter().enumerate() {
            total_sizes[p] += cnt;
        }
        seg_sizes.sort_unstable();
        assert_eq!(
            seg_sizes,
            vec![HALF, HALF],
            "each segment (including reopened delta) must preserve [256, 256] instead of collapsing to [0, 512]"
        );
    }
    total_sizes.sort_unstable();
    assert_eq!(total_sizes, [2 * HALF, 2 * HALF]);
}

#[tokio::test]
async fn test_reopen_and_append_sub_unit_collinear_shifted_distribution_preserves_l2() {
    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::index::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::vector::bq::RQBuildParams;

    const DIM: usize = 8;
    const HALF: usize = 256;

    let schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        false,
    )]));
    let dir = TempStrDir::default();
    let batch0 = make_collinear_pair_batch(&schema, HALF, 0.875, 1.0);
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch0)], schema.clone()),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();

    // Fresh build on {0.875, 1.0} produces SubUnitOnly centroids and [256, 256].
    let ivf_params = IvfBuildParams {
        num_partitions: Some(2),
        sample_rate: 256,
        max_iters: 20,
        ..Default::default()
    };
    let index_params =
        VectorIndexParams::with_ivf_rq_params(MetricType::Dot, ivf_params, RQBuildParams::new(4));
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &index_params,
        true,
    )
    .await
    .unwrap();

    // Reopen and append {0.875, 1.5}: combined dataset has mean = 1.0625 > 1.0
    // and CV = 0.2425. Reopened resolution must still select L2 so the delta
    // preserves [256, 256] instead of collapsing to [0, 512].
    let mut reopened = Dataset::open(dir.as_str()).await.unwrap();
    let shifted1 = make_collinear_pair_batch(&schema, HALF, 0.875, 1.5);
    reopened
        .append(
            RecordBatchIterator::new(vec![Ok(shifted1)], schema.clone()),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    reopened
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let indices_after_append = reopened.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(indices_after_append.len(), 2);
    for meta in &indices_after_append {
        let seg = reopened
            .open_vector_index("vector", &meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let mut seg_sizes: Vec<usize> = (0..2).map(|p| seg.partition_size(p)).collect();
        seg_sizes.sort_unstable();
        assert_eq!(
            seg_sizes,
            vec![HALF, HALF],
            "shifted append ({{0.875, 1.5}}, combined mean=1.0625) must stay on L2 and keep [256, 256]"
        );
    }

    // Merge both segments into a single segment (still keeping the SubUnitOnly
    // {0.875, 1.0} centroids, while effective_frags now spans mean=1.0625),
    // then append another {0.875, 1.5} batch. Direct stored-assignment verification
    // must keep selecting L2 and preserve [256, 256] on the new delta.
    let mut merge_opts = OptimizeOptions::default();
    merge_opts.num_indices_to_merge = Some(2);
    reopened.optimize_indices(&merge_opts).await.unwrap();
    let shifted2 = make_collinear_pair_batch(&schema, HALF, 0.875, 1.5);
    reopened
        .append(
            RecordBatchIterator::new(vec![Ok(shifted2)], schema.clone()),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    reopened
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let indices_after_merge_append = reopened.load_indices_by_name("vec_idx").await.unwrap();
    let mut totals = [0usize; 2];
    for meta in &indices_after_merge_append {
        let seg = reopened
            .open_vector_index("vector", &meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let mut seg_sizes: Vec<usize> = (0..2).map(|p| seg.partition_size(p)).collect();
        for (p, &cnt) in seg_sizes.iter().enumerate() {
            totals[p] += cnt;
        }
        seg_sizes.sort_unstable();
        assert!(
            seg_sizes == vec![HALF, HALF] || seg_sizes == vec![2 * HALF, 2 * HALF],
            "merged and post-merge shifted delta segments must remain balanced, got {:?}",
            seg_sizes
        );
    }
    totals.sort_unstable();
    assert_eq!(totals, [3 * HALF, 3 * HALF]);
}

#[tokio::test]
async fn test_reopen_orthogonal_sub_unit_l2_and_coreset_dot_ignore_appended_shift() {
    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::index::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use crate::index::vector::builder::ExistingIndex;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::vector::bq::RQBuildParams;

    const DIM: usize = 8;
    const HALF: usize = 256;
    let make_orthogonal_pair = |schema: &Arc<Schema>, norm_a: f32, norm_b: f32| -> RecordBatch {
        let mut flat = Vec::with_capacity(2 * HALF * DIM);
        for i in 0..HALF {
            let jitter = ((i as f32) - (HALF as f32 / 2.0)) * 1e-5;
            flat.extend_from_slice(&[norm_a, jitter, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        for i in 0..HALF {
            let jitter = ((i as f32) - (HALF as f32 / 2.0)) * 1e-5;
            flat.extend_from_slice(&[jitter, norm_b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap()
    };

    let schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        false,
    )]));
    let dir = TempStrDir::default();
    let batch0 = make_orthogonal_pair(&schema, 0.5, 1.0);
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch0)], schema.clone()),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();

    // Orthogonal sub-unit adaptive L2 ({0.5*e0, 1.0*e1}): L2 and Dot agree on all
    // existing rows (Layer-1 tie), so resolution falls back to probing the original
    // indexed fragment (Layer 2) while ignoring newly appended {0.5*e0, 2.5*e1}
    // rows that push full-dataset mean to 1.125 > 1.0.
    let ivf_params = IvfBuildParams {
        num_partitions: Some(2),
        sample_rate: 256,
        max_iters: 20,
        ..Default::default()
    };
    let index_params =
        VectorIndexParams::with_ivf_rq_params(MetricType::Dot, ivf_params, RQBuildParams::new(4));
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &index_params,
        true,
    )
    .await
    .unwrap();

    let shifted = make_orthogonal_pair(&schema, 0.5, 2.5);
    ds.append(
        RecordBatchIterator::new(vec![Ok(shifted)], schema.clone()),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let reopened = Dataset::open(dir.as_str()).await.unwrap();
    let metas = reopened.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(metas.len(), 1);
    let idx = reopened
        .open_vector_index("vector", &metas[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let effective = metas[0]
        .effective_fragment_bitmap(reopened.fragment_bitmap())
        .unwrap();
    let deleted = metas[0]
        .deleted_fragment_bitmap(reopened.fragment_bitmap())
        .unwrap();
    let source = ExistingIndex::from_dataset(
        idx.clone(),
        reopened.clone(),
        effective,
        deleted,
        metas[0].results_are_row_addrs(),
    );
    let centroids = idx.ivf_model().centroids.clone().unwrap();
    assert!(
        resolve_reopened_dot_l2_assignment(Some(&centroids), std::slice::from_ref(&source))
            .unwrap(),
        "orthogonal sub-unit L2 must resolve to L2 from persisted metadata despite shifted unindexed append"
    );
    assert!(
        !source.filter_is_built(),
        "reopen policy resolution must not initialize ExistingIndex::old_data_filter"
    );

    // Symmetric check: streaming-coreset Dot index on unit-norm data followed by
    // a high-CV sub-unit append ({0.5, 1.0}) must remain on Dot.
    let co_dir = TempStrDir::default();
    let mut rng = SmallRng::seed_from_u64(0x6c64_2232_d07a);
    const CO_ROWS: usize = 6_000;
    const CO_DIM: usize = 16;
    let co_schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            CO_DIM as i32,
        ),
        false,
    )]));
    let mut co_flat = Vec::with_capacity(CO_ROWS * CO_DIM);
    for _ in 0..CO_ROWS {
        let mut v = [0.0_f32; CO_DIM];
        let mut sq = 0.0_f32;
        for x in &mut v {
            *x = rng.random_range(-1.0_f32..1.0_f32);
            sq += *x * *x;
        }
        let inv = sq.sqrt().max(1e-6).recip();
        for x in v {
            co_flat.push(x * inv);
        }
    }
    let co_fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(co_flat), CO_DIM as i32)
            .unwrap();
    let co_batch = RecordBatch::try_new(co_schema.clone(), vec![Arc::new(co_fsl)]).unwrap();
    let mut co_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(co_batch)], co_schema.clone()),
        co_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let mut co_ivf = IvfBuildParams::new(300);
    co_ivf.sample_rate = 16;
    co_ivf.streaming_sample_rate = Some(4);
    co_ivf.max_iters = 5;
    let co_params =
        VectorIndexParams::with_ivf_rq_params(MetricType::Dot, co_ivf, RQBuildParams::new(4));
    co_ds
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("co_idx".to_string()),
            &co_params,
            true,
        )
        .await
        .unwrap();

    // Append high-CV sub-unit rows {0.5, 1.0} (enough to raise combined CV > 0.04).
    let mut shift_flat = Vec::with_capacity(CO_ROWS * CO_DIM);
    for r in 0..CO_ROWS {
        let target_norm = if r % 2 == 0 { 0.5_f32 } else { 1.0_f32 };
        let mut v = [0.0_f32; CO_DIM];
        let mut sq = 0.0_f32;
        for x in &mut v {
            *x = rng.random_range(-1.0_f32..1.0_f32);
            sq += *x * *x;
        }
        let scale = target_norm / sq.sqrt().max(1e-6);
        for x in v {
            shift_flat.push(x * scale);
        }
    }
    let shift_fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(shift_flat), CO_DIM as i32)
            .unwrap();
    let shift_batch = RecordBatch::try_new(co_schema.clone(), vec![Arc::new(shift_fsl)]).unwrap();
    co_ds
        .append(
            RecordBatchIterator::new(vec![Ok(shift_batch)], co_schema.clone()),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    let co_reopened = Dataset::open(co_dir.as_str()).await.unwrap();
    let co_metas = co_reopened.load_indices_by_name("co_idx").await.unwrap();
    assert_eq!(co_metas.len(), 1);
    let co_idx = co_reopened
        .open_vector_index("vector", &co_metas[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let co_effective = co_metas[0]
        .effective_fragment_bitmap(co_reopened.fragment_bitmap())
        .unwrap();
    let co_deleted = co_metas[0]
        .deleted_fragment_bitmap(co_reopened.fragment_bitmap())
        .unwrap();
    let co_source = ExistingIndex::from_dataset(
        co_idx.clone(),
        co_reopened.clone(),
        co_effective,
        co_deleted,
        co_metas[0].results_are_row_addrs(),
    );
    let co_centroids = co_idx.ivf_model().centroids.clone().unwrap();
    assert!(
        has_non_unit_centroids(Some(&co_centroids)),
        "streaming-coreset Dot IVF_RQ index preserves bit-identical un-normalized SubUnitOnly centroids"
    );
    assert!(
        !resolve_reopened_dot_l2_assignment(Some(&co_centroids), std::slice::from_ref(&co_source))
            .unwrap(),
        "streaming-coreset Dot index must stay on Dot even after appending high-CV sub-unit rows"
    );
    assert!(
        !co_source.filter_is_built(),
        "reopen policy resolution must not initialize ExistingIndex::old_data_filter"
    );
}

#[tokio::test]
async fn test_reopen_after_orthogonal_merge_sub_unit_delete_and_cross_table_initialize() {
    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::index::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use arrow_array::Int32Array;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::vector::bq::RQBuildParams;

    const DIM: usize = 8;
    const HALF: usize = 256;

    // 1. Orthogonal {0.5*e0, 1.0*e1} -> append {0.5*e0, 2.5*e1} -> fixed-partition merge
    // (merged coverage mean = 1.125 > 1.0, L2 and Dot agree on all existing rows) ->
    // append {0.25*e1, 2.5*e1}: L2 preserves [256, 256], Dot collapses to [0, 512].
    let orth_schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        false,
    )]));
    let make_pair_on_axes = |axis_a: usize, norm_a: f32, axis_b: usize, norm_b: f32| {
        let mut flat = Vec::with_capacity(2 * HALF * DIM);
        for i in 0..HALF {
            let jitter = ((i as f32) - (HALF as f32 / 2.0)) * 1e-5;
            let mut v = [0.0_f32; DIM];
            v[axis_a] = norm_a;
            v[2] = jitter;
            flat.extend_from_slice(&v);
        }
        for i in 0..HALF {
            let jitter = ((i as f32) - (HALF as f32 / 2.0)) * 1e-5;
            let mut v = [0.0_f32; DIM];
            v[axis_b] = norm_b;
            v[2] = jitter;
            flat.extend_from_slice(&v);
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap();
        RecordBatch::try_new(orth_schema.clone(), vec![Arc::new(fsl)]).unwrap()
    };

    let orth_dir = TempStrDir::default();
    let mut orth_ds = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(make_pair_on_axes(0, 0.5, 1, 1.0))],
            orth_schema.clone(),
        ),
        orth_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let ivf_params = IvfBuildParams {
        num_partitions: Some(2),
        sample_rate: 256,
        max_iters: 20,
        ..Default::default()
    };
    let index_params = VectorIndexParams::with_ivf_rq_params(
        MetricType::Dot,
        ivf_params.clone(),
        RQBuildParams::new(4),
    );
    orth_ds
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &index_params,
            true,
        )
        .await
        .unwrap();
    orth_ds
        .append(
            RecordBatchIterator::new(
                vec![Ok(make_pair_on_axes(0, 0.5, 1, 2.5))],
                orth_schema.clone(),
            ),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    let mut merge_opts = OptimizeOptions::default();
    merge_opts.num_indices_to_merge = Some(2);
    orth_ds.optimize_indices(&merge_opts).await.unwrap();

    let mut orth_reopened = Dataset::open(orth_dir.as_str()).await.unwrap();
    orth_reopened
        .append(
            RecordBatchIterator::new(
                vec![Ok(make_pair_on_axes(1, 0.25, 1, 2.5))],
                orth_schema.clone(),
            ),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    orth_reopened
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let orth_metas = orth_reopened.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(orth_metas.len(), 2);
    let delta_seg = orth_reopened
        .open_vector_index("vector", &orth_metas[1].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut delta_sizes: Vec<usize> = (0..2).map(|p| delta_seg.partition_size(p)).collect();
    delta_sizes.sort_unstable();
    assert_eq!(
        delta_sizes,
        vec![HALF, HALF],
        "post-merge orthogonal sub-unit adaptive L2 must keep L2 on {{0.25*e1, 2.5*e1}} delta"
    );

    // 2. Collinear {0.875*e0, 1.0*e0} -> delete ALL 0.875 rows (remaining dataset CV ~ 0)
    // -> reopen and append {0.875*e0, 1.0*e0}: must stay on L2 and produce [256, 256].
    let del_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                DIM as i32,
            ),
            false,
        ),
    ]));
    let make_collinear_with_id = |start_id: i32, norm_a: f32, norm_b: f32| {
        let ids: Vec<i32> = (start_id..start_id + (2 * HALF) as i32).collect();
        let fsl = make_collinear_pair_fsl(HALF, norm_a, norm_b);
        RecordBatch::try_new(
            del_schema.clone(),
            vec![Arc::new(Int32Array::from(ids)), Arc::new(fsl)],
        )
        .unwrap()
    };

    let del_dir = TempStrDir::default();
    let mut del_ds = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(make_collinear_with_id(0, 0.875, 1.0))],
            del_schema.clone(),
        ),
        del_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    del_ds
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &index_params,
            true,
        )
        .await
        .unwrap();
    del_ds.delete(&format!("id < {HALF}")).await.unwrap();

    let mut del_reopened = Dataset::open(del_dir.as_str()).await.unwrap();
    del_reopened
        .append(
            RecordBatchIterator::new(
                vec![Ok(make_collinear_with_id(10_000, 0.875, 1.0))],
                del_schema.clone(),
            ),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    del_reopened
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let del_metas = del_reopened.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(del_metas.len(), 2);
    let del_delta = del_reopened
        .open_vector_index("vector", &del_metas[1].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut del_delta_sizes: Vec<usize> = (0..2).map(|p| del_delta.partition_size(p)).collect();
    del_delta_sizes.sort_unstable();
    assert_eq!(
        del_delta_sizes,
        vec![HALF, HALF],
        "deleting all 0.875 rows must not cause reopen to fall back to Dot on subsequent append"
    );

    // 3. Cross-table `initialize_index`: source table has {0.875, 1.0} adaptive L2,
    // target table has {0.875, 1.5} (mean = 1.1875 > 1.0). Source policy must carry
    // over so target gets [256, 256] instead of collapsing to [0, 512].
    let src_dir = TempStrDir::default();
    let mut src_ds = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(make_pair_on_axes(0, 0.875, 0, 1.0))],
            orth_schema.clone(),
        ),
        src_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    src_ds
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &index_params,
            true,
        )
        .await
        .unwrap();

    let dst_dir = TempStrDir::default();
    let mut dst_ds = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(make_pair_on_axes(0, 0.875, 0, 1.5))],
            orth_schema.clone(),
        ),
        dst_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    dst_ds.initialize_index(&src_ds, "vec_idx").await.unwrap();

    let dst_metas = dst_ds.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(dst_metas.len(), 1);
    let dst_idx = dst_ds
        .open_vector_index("vector", &dst_metas[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut dst_sizes: Vec<usize> = (0..2).map(|p| dst_idx.partition_size(p)).collect();
    dst_sizes.sort_unstable();
    assert_eq!(
        dst_sizes,
        vec![HALF, HALF],
        "cross-table initialize_index must preserve source adaptive L2 policy on shifted target"
    );

    // 4. R15 Blocker #1: Orthogonal sub-unit adaptive L2 ({0.875*e0, 1.0*e1}) ->
    // delete ALL 0.875*e0 rows -> reopen -> append {0.5*(e0+e1), 2.5*e1}:
    // L2 separates into [256, 256], whereas Dot collapses to [0, 512].
    let make_orth_with_id = |start_id: i32, vec_a: [f32; DIM], vec_b: [f32; DIM]| {
        let ids: Vec<i32> = (start_id..start_id + (2 * HALF) as i32).collect();
        let mut flat = Vec::with_capacity(2 * HALF * DIM);
        for i in 0..HALF {
            let jitter = ((i as f32) - (HALF as f32 / 2.0)) * 1e-5;
            let mut v = vec_a;
            v[2] = jitter;
            flat.extend_from_slice(&v);
        }
        for i in 0..HALF {
            let jitter = ((i as f32) - (HALF as f32 / 2.0)) * 1e-5;
            let mut v = vec_b;
            v[2] = jitter;
            flat.extend_from_slice(&v);
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap();
        RecordBatch::try_new(
            del_schema.clone(),
            vec![Arc::new(Int32Array::from(ids)), Arc::new(fsl)],
        )
        .unwrap()
    };
    let orth_del_dir = TempStrDir::default();
    let mut orth_del_ds = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(make_orth_with_id(
                0,
                [0.875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ))],
            del_schema.clone(),
        ),
        orth_del_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    orth_del_ds
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &index_params,
            true,
        )
        .await
        .unwrap();
    orth_del_ds.delete(&format!("id < {HALF}")).await.unwrap();

    let mut orth_del_reopened = Dataset::open(orth_del_dir.as_str()).await.unwrap();
    orth_del_reopened
        .append(
            RecordBatchIterator::new(
                vec![Ok(make_orth_with_id(
                    10_000,
                    [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ))],
                del_schema.clone(),
            ),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    orth_del_reopened
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let orth_del_metas = orth_del_reopened
        .load_indices_by_name("vec_idx")
        .await
        .unwrap();
    assert_eq!(orth_del_metas.len(), 2);
    let orth_del_delta = orth_del_reopened
        .open_vector_index("vector", &orth_del_metas[1].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut orth_del_sizes: Vec<usize> = (0..2).map(|p| orth_del_delta.partition_size(p)).collect();
    orth_del_sizes.sort_unstable();
    assert_eq!(
        orth_del_sizes,
        vec![HALF, HALF],
        "deleting all orthogonal sub-unit rows must keep L2 on reopen and preserve [256, 256]"
    );

    // 5. R15 Blocker #2: Cross-table `initialize_index` from orthogonal
    // {0.875*e0, 1.0*e1} source onto {1.4*e0, 0.5*e1} target -> reopen target
    // -> append {0.5*(e0+e1), 2.5*e1}: must keep L2 and preserve [256, 256]
    // (rather than centroid-mean voting Dot because d_dot=0.125 < d_l2=0.525).
    let orth_src_dir = TempStrDir::default();
    let mut orth_src_ds = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(make_pair_on_axes(0, 0.875, 1, 1.0))],
            orth_schema.clone(),
        ),
        orth_src_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    orth_src_ds
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &index_params,
            true,
        )
        .await
        .unwrap();

    let orth_dst_dir = TempStrDir::default();
    let mut orth_dst_ds = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(make_pair_on_axes(0, 1.4, 1, 0.5))],
            orth_schema.clone(),
        ),
        orth_dst_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    orth_dst_ds
        .initialize_index(&orth_src_ds, "vec_idx")
        .await
        .unwrap();

    let mut orth_dst_reopened = Dataset::open(orth_dst_dir.as_str()).await.unwrap();
    let make_diag_and_axis = || {
        let mut flat = Vec::with_capacity(2 * HALF * DIM);
        for i in 0..HALF {
            let jitter = ((i as f32) - (HALF as f32 / 2.0)) * 1e-5;
            flat.extend_from_slice(&[0.5, 0.5, jitter, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        for i in 0..HALF {
            let jitter = ((i as f32) - (HALF as f32 / 2.0)) * 1e-5;
            flat.extend_from_slice(&[0.0, 2.5, jitter, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap();
        RecordBatch::try_new(orth_schema.clone(), vec![Arc::new(fsl)]).unwrap()
    };
    orth_dst_reopened
        .append(
            RecordBatchIterator::new(vec![Ok(make_diag_and_axis())], orth_schema.clone()),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    orth_dst_reopened
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let orth_dst_metas = orth_dst_reopened
        .load_indices_by_name("vec_idx")
        .await
        .unwrap();
    assert_eq!(orth_dst_metas.len(), 2);
    let orth_dst_delta = orth_dst_reopened
        .open_vector_index("vector", &orth_dst_metas[1].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut orth_dst_delta_sizes: Vec<usize> =
        (0..2).map(|p| orth_dst_delta.partition_size(p)).collect();
    orth_dst_delta_sizes.sort_unstable();
    assert_eq!(
        orth_dst_delta_sizes,
        vec![HALF, HALF],
        "reopened cross-table initialized target ({{1.4*e0, 0.5*e1}}) must stay on L2 and preserve [256, 256]"
    );

    // 6. Scale both R15 blockers past the streaming-coreset threshold (k = 260 > 256)
    // to verify the `k > 256` Layer-1/Layer-2 disambiguation itself holds:
    // (a) deleting all sub-unit rows in a k = 260 SubUnitOnly L2 index stays on L2;
    // (b) cross-table initialize onto shifted {1.4*e_i, 0.5*e_j} (mean = 0.95) does
    //     NOT falsely vote Dot in `vote_sub_unit_centroid_means` and stays on L2.
    use crate::index::vector::builder::ExistingIndex;
    const K_LARGE: usize = 260;
    const HALF_K: usize = K_LARGE / 2;
    const ROWS_LARGE: usize = K_LARGE * 4;
    let make_large_k_batch = |start_id: i32, sub_norm: f32, unit_norm: f32| {
        let ids: Vec<i32> = (start_id..start_id + ROWS_LARGE as i32).collect();
        let mut flat = Vec::with_capacity(ROWS_LARGE * DIM);
        for row in 0..ROWS_LARGE {
            let is_sub = row < ROWS_LARGE / 2;
            let local_part = (row % (ROWS_LARGE / 2)) % HALF_K;
            let rep = (row % (ROWS_LARGE / 2)) / HALF_K;
            let norm = if is_sub { sub_norm } else { unit_norm };
            let angle = (local_part as f32) * (std::f32::consts::TAU / HALF_K as f32);
            // Place sub-unit and unit clusters in disjoint orthogonal 4D subspaces
            // so `L2` and `Dot` agree on every existing row (forcing Layer-1B/Layer-2).
            let plane = if is_sub {
                (local_part % 2) * 2
            } else {
                4 + (local_part % 2) * 2
            };
            let mut v = [0.0_f32; DIM];
            v[plane] = angle.cos() * norm;
            v[plane + 1] = angle.sin() * norm;
            v[plane] += (rep as f32) * 1e-4;
            flat.extend_from_slice(&v);
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap();
        RecordBatch::try_new(
            del_schema.clone(),
            vec![Arc::new(Int32Array::from(ids)), Arc::new(fsl)],
        )
        .unwrap()
    };

    let mut large_ivf = IvfBuildParams::new(K_LARGE);
    large_ivf.sample_rate = 4;
    large_ivf.max_iters = 5;
    let large_params =
        VectorIndexParams::with_ivf_rq_params(MetricType::Dot, large_ivf, RQBuildParams::new(4));

    let large_del_dir = TempStrDir::default();
    let mut large_del_ds = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(make_large_k_batch(0, 0.875, 1.0))],
            del_schema.clone(),
        ),
        large_del_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    large_del_ds
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &large_params,
            true,
        )
        .await
        .unwrap();

    // (a) Delete all 0.875 sub-unit rows (`id < ROWS_LARGE / 2`) and confirm
    //     `resolve_reopened_dot_l2_assignment` stays `true` (L2).
    large_del_ds
        .delete(&format!("id < {}", ROWS_LARGE / 2))
        .await
        .unwrap();
    let large_del_reopened = Dataset::open(large_del_dir.as_str()).await.unwrap();
    let ld_metas = large_del_reopened
        .load_indices_by_name("vec_idx")
        .await
        .unwrap();
    let ld_idx = large_del_reopened
        .open_vector_index("vector", &ld_metas[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let ld_centroids = ld_idx.ivf_model().centroids.clone().unwrap();
    assert!(has_non_unit_centroids(Some(&ld_centroids)));
    let ld_source = ExistingIndex::from_dataset(
        ld_idx.clone(),
        large_del_reopened.clone(),
        ld_metas[0]
            .effective_fragment_bitmap(large_del_reopened.fragment_bitmap())
            .unwrap(),
        ld_metas[0]
            .deleted_fragment_bitmap(large_del_reopened.fragment_bitmap())
            .unwrap(),
        ld_metas[0].results_are_row_addrs(),
    );
    assert!(
        resolve_reopened_dot_l2_assignment(Some(&ld_centroids), std::slice::from_ref(&ld_source))
            .unwrap(),
        "k=260 SubUnitOnly L2 index with all sub-unit rows deleted must stay on L2"
    );

    // (b) R16 Blocker #2: Cross-table `initialize_index` at k=260 from {0.875, 1.0}
    //     source onto ALL THREE shifted targets:
    //     - {1.4, 0.5} (mean=0.95)
    //     - {1.4, 1.0} (mean=1.20 > 1.0, CV=0.167, R16 counterexample)
    //     - {1.0, 1.0} (mean=1.00, CV=0.0, R16 counterexample)
    //     Every reopened target must persist `lance:ivf_dot_l2_assignment=true` and
    //     stay on L2, including after a subsequent reopened append!
    let large_src_dir = TempStrDir::default();
    let mut large_src_ds = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(make_large_k_batch(0, 0.875, 1.0))],
            del_schema.clone(),
        ),
        large_src_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    large_src_ds
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &large_params,
            true,
        )
        .await
        .unwrap();
    for &(dst_sub_norm, dst_unit_norm) in &[(1.4_f32, 0.5_f32), (1.4, 1.0), (1.0, 1.0)] {
        let large_dst_dir = TempStrDir::default();
        let mut large_dst_ds = Dataset::write(
            RecordBatchIterator::new(
                vec![Ok(make_large_k_batch(0, dst_sub_norm, dst_unit_norm))],
                del_schema.clone(),
            ),
            large_dst_dir.as_str(),
            None,
        )
        .await
        .unwrap();
        large_dst_ds
            .initialize_index(&large_src_ds, "vec_idx")
            .await
            .unwrap();
        let mut large_dst_reopened = Dataset::open(large_dst_dir.as_str()).await.unwrap();
        let ldst_metas = large_dst_reopened
            .load_indices_by_name("vec_idx")
            .await
            .unwrap();
        let ldst_idx = large_dst_reopened
            .open_vector_index("vector", &ldst_metas[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ldst_centroids = ldst_idx.ivf_model().centroids.clone().unwrap();
        let ldst_source = ExistingIndex::from_dataset(
            ldst_idx.clone(),
            large_dst_reopened.clone(),
            ldst_metas[0]
                .effective_fragment_bitmap(large_dst_reopened.fragment_bitmap())
                .unwrap(),
            ldst_metas[0]
                .deleted_fragment_bitmap(large_dst_reopened.fragment_bitmap())
                .unwrap(),
            ldst_metas[0].results_are_row_addrs(),
        );
        assert!(
            resolve_reopened_dot_l2_assignment(
                Some(&ldst_centroids),
                std::slice::from_ref(&ldst_source),
            )
            .unwrap(),
            "k=260 reopened cross-table initialized target ({{{dst_sub_norm}, {dst_unit_norm}}}) must stay on L2"
        );
        large_dst_reopened
            .append(
                RecordBatchIterator::new(
                    vec![Ok(make_large_k_batch(10_000, 0.875, 1.0))],
                    del_schema.clone(),
                ),
                Some(WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        large_dst_reopened
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let after_metas = large_dst_reopened
            .load_indices_by_name("vec_idx")
            .await
            .unwrap();
        assert_eq!(after_metas.len(), 2);
        let delta_idx = large_dst_reopened
            .open_vector_index("vector", &after_metas[1].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            index_uses_dot_l2_assignment(delta_idx.as_ref()),
            Some(true),
            "delta appended to k=260 initialized target ({{{dst_sub_norm}, {dst_unit_norm}}}) must keep L2 policy"
        );
    }

    // 7. R16 Blocker #3: Legacy / low-CV streaming-coreset Dot index (k = 300 > 256,
    //    SubUnitOnly centroids, NO metadata key on disk) shrunk by `join` to k <= 256
    //    OR with deleted/emptied partitions MUST remain Dot (`false`) on reopen!
    let join_dir = TempStrDir::default();
    let mut rng = SmallRng::seed_from_u64(0x6c64_2232_101a);
    const J_ROWS: usize = 6_000;
    const J_DIM: usize = 16;
    let join_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                J_DIM as i32,
            ),
            false,
        ),
    ]));
    let j_ids: Vec<i32> = (0..J_ROWS as i32).collect();
    let mut j_flat = Vec::with_capacity(J_ROWS * J_DIM);
    for _ in 0..J_ROWS {
        let mut v = [0.0_f32; J_DIM];
        let mut sq = 0.0_f32;
        for x in &mut v {
            *x = rng.random_range(-1.0_f32..1.0_f32);
            sq += *x * *x;
        }
        let inv = sq.sqrt().max(1e-6).recip();
        for x in v {
            j_flat.push(x * inv);
        }
    }
    let j_fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(j_flat), J_DIM as i32).unwrap();
    let j_batch = RecordBatch::try_new(
        join_schema.clone(),
        vec![Arc::new(Int32Array::from(j_ids)), Arc::new(j_fsl)],
    )
    .unwrap();
    let mut join_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(j_batch)], join_schema.clone()),
        join_dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let mut j_ivf = IvfBuildParams::new(258);
    j_ivf.sample_rate = 16;
    j_ivf.streaming_sample_rate = Some(4);
    j_ivf.max_iters = 5;
    let j_params =
        VectorIndexParams::with_ivf_rq_params(MetricType::Dot, j_ivf, RQBuildParams::new(4));
    join_ds
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("j_idx".to_string()),
            &j_params,
            true,
        )
        .await
        .unwrap();
    // Delete most rows and run rebalancing join so k shrinks from 258 -> <= 256
    // while surviving centroids remain SubUnitOnly.
    join_ds.delete("id >= 600").await.unwrap();
    let mut join_opts = OptimizeOptions::default();
    join_opts.enable_partition_rebalancing = true;
    join_ds.optimize_indices(&join_opts).await.unwrap();

    let join_reopened = Dataset::open(join_dir.as_str()).await.unwrap();
    let j_metas = join_reopened.load_indices_by_name("j_idx").await.unwrap();
    assert_eq!(j_metas.len(), 1);
    let j_idx = join_reopened
        .open_vector_index("vector", &j_metas[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        j_idx.ivf_model().num_partitions() <= 256,
        "expected join to shrink k=258 streaming-coreset Dot index to <= 256, got {}",
        j_idx.ivf_model().num_partitions()
    );
    assert!(
        has_non_unit_centroids(j_idx.ivf_model().centroids_array()),
        "surviving streaming-coreset Dot centroids remain SubUnitOnly after join"
    );
    let j_source = ExistingIndex::unfiltered(j_idx.clone(), j_metas[0].results_are_row_addrs());
    assert!(
        !resolve_reopened_dot_l2_assignment(
            j_idx.ivf_model().centroids_array(),
            std::slice::from_ref(&j_source),
        )
        .unwrap(),
        "legacy/low-CV streaming-coreset Dot index shrunk to k <= 256 by join must stay on Dot"
    );

    // 8. Remap preserves `lance:ivf_dot_l2_assignment=true` in both index.idx and auxiliary.idx.
    let remap_src_metas = orth_src_ds.load_indices_by_name("vec_idx").await.unwrap();
    let remap_src_idx = orth_src_ds
        .open_vector_index("vector", &remap_src_metas[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        index_uses_dot_l2_assignment(remap_src_idx.as_ref()),
        Some(true)
    );
    let remapped_uuid = Uuid::new_v4();
    let identity_map =
        RowAddrTranslator::sync(lance_core::utils::row_addr_remap::RowAddrRemap::empty());
    crate::index::vector::ivf::remap_index_file_v3_with_budget(
        &orth_src_ds,
        &remapped_uuid,
        remap_src_idx,
        &identity_map,
        "vector".to_string(),
        None,
        None,
    )
    .await
    .unwrap();
    let remapped_dir = orth_src_ds.indices_dir().join(remapped_uuid.to_string());
    let remap_storage = orth_src_ds.table_state.storage.as_ref();
    let remap_sched = ScanScheduler::new(
        Arc::new(remap_storage.clone()),
        SchedulerConfig::max_bandwidth(remap_storage),
    );
    for file_name in [INDEX_FILE_NAME, INDEX_AUXILIARY_FILE_NAME] {
        let fh = remap_sched
            .open_file(
                &remapped_dir.clone().join(file_name),
                &CachedFileSize::unknown(),
            )
            .await
            .unwrap();
        let reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(
            reader
                .metadata()
                .file_schema
                .metadata
                .get(IVF_DOT_L2_ASSIGNMENT_METADATA_KEY)
                .map(String::as_str),
            Some("true"),
            "remapped adaptive-L2 {file_name} must preserve {IVF_DOT_L2_ASSIGNMENT_METADATA_KEY}=true"
        );
    }

    // 9. Distributed merge (`merge_partial_vector_auxiliary_files` +
    //    `write_root_vector_index_from_auxiliary`) preserves `lance:ivf_dot_l2_assignment=true`
    //    and rejects shards with mismatched policies.
    let shard0_aux = orth_src_ds
        .indices_dir()
        .join(remap_src_metas[0].uuid.to_string())
        .join(INDEX_AUXILIARY_FILE_NAME);
    let shard1_aux = remapped_dir.join(INDEX_AUXILIARY_FILE_NAME);
    let merged_uuid = Uuid::new_v4();
    let merged_dir = orth_src_ds.indices_dir().join(merged_uuid.to_string());
    lance_index::vector::distributed::index_merger::merge_partial_vector_auxiliary_files(
        remap_storage,
        &[shard0_aux.clone(), shard1_aux],
        &merged_dir,
        noop_progress(),
    )
    .await
    .unwrap();
    write_root_vector_index_from_auxiliary(
        remap_storage,
        &merged_dir,
        Some(IndexType::IvfRq),
        &[],
        noop_progress(),
    )
    .await
    .unwrap();
    for file_name in [INDEX_FILE_NAME, INDEX_AUXILIARY_FILE_NAME] {
        let fh = remap_sched
            .open_file(
                &merged_dir.clone().join(file_name),
                &CachedFileSize::unknown(),
            )
            .await
            .unwrap();
        let reader = V2Reader::try_open(
            fh,
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            V2ReaderOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(
            reader
                .metadata()
                .file_schema
                .metadata
                .get(IVF_DOT_L2_ASSIGNMENT_METADATA_KEY)
                .map(String::as_str),
            Some("true"),
            "distributed-merged adaptive-L2 {file_name} must preserve {IVF_DOT_L2_ASSIGNMENT_METADATA_KEY}=true"
        );
    }
    let merged_opened = Arc::new(
        crate::index::vector::ivf::v2::IVFIndex::<FlatIndex, RabitQuantizer>::try_new(
            orth_src_ds.table_state.storage.clone(),
            orth_src_ds.indices_dir(),
            merged_uuid,
            None,
            orth_src_ds.table_state.metadata_cache.as_ref(),
            orth_src_ds.index_cache.for_index(&merged_uuid, None),
            std::collections::HashMap::new(),
            Default::default(),
        )
        .await
        .unwrap(),
    );
    assert_eq!(
        index_uses_dot_l2_assignment(merged_opened.as_ref()),
        Some(true),
        "opened distributed-merged IVF_RQ index must report dot_l2_assignment() == true"
    );

    // Mismatch check: build a Dot-only shard with identical centroids + quantizer via
    // `with_ivf` (`dot_l2_assignment = Some(false)`) and verify distributed merge errors.
    let dot_shard_uuid = Uuid::new_v4();
    let dot_shard_dir = orth_src_ds.indices_dir().join(dot_shard_uuid.to_string());
    let mut dot_builder =
        crate::index::vector::builder::IvfIndexBuilder::<FlatIndex, RabitQuantizer>::new(
            orth_src_ds.clone(),
            "vector".to_string(),
            dot_shard_dir.clone(),
            DistanceType::Dot,
            create_owned_ivf_shuffler(2, dataset_format_version(&orth_src_ds), None).unwrap(),
            None,
            None,
            (),
            None,
        )
        .unwrap();
    dot_builder
        .with_ivf(merged_opened.ivf_model().clone())
        .with_quantizer(merged_opened.quantizer().try_into().unwrap());
    dot_builder.build().await.unwrap();
    let mismatch_dir = orth_src_ds.indices_dir().join(Uuid::new_v4().to_string());
    let mismatch_err =
        lance_index::vector::distributed::index_merger::merge_partial_vector_auxiliary_files(
            remap_storage,
            &[shard0_aux, dot_shard_dir.join(INDEX_AUXILIARY_FILE_NAME)],
            &mismatch_dir,
            noop_progress(),
        )
        .await
        .unwrap_err();
    assert!(
        mismatch_err
            .to_string()
            .contains("mismatched IVF dot L2 assignment policy"),
        "expected policy mismatch error, got: {mismatch_err}"
    );
}

#[tokio::test]
async fn test_mixed_dot_l2_assignment_policy_merge_and_overlay_refresh_rejected_both_orders() {
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::dataset::{CommitBuilder, WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::index::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use crate::index::vector::builder::ExistingIndex;
    use crate::index::vector::ivf::{
        PlanningModelByteBudget, VectorSegmentModelRef, inspect_vector_segment_planning_model,
        validate_shared_vector_model, vector_models_match, vector_models_share_merge_model,
    };
    use arrow_array::UInt64Array;
    use lance_core::ROW_ADDR;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::vector::bq::RQBuildParams;
    use lance_index::vector::bq::builder::RabitQuantizer;
    use lance_index::vector::flat::index::FlatIndex;
    use roaring::RoaringBitmap;

    const DIM: usize = 8;
    const HALF: usize = 128;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        false,
    )]));
    let make_batch = |scale_a: f32, scale_b: f32| -> RecordBatch {
        let mut flat = Vec::with_capacity(2 * HALF * DIM);
        for i in 0..HALF {
            let jitter = ((i as f32) - (HALF as f32 / 2.0)) * 1e-5;
            flat.extend_from_slice(&[scale_a, jitter, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        for i in 0..HALF {
            let jitter = ((i as f32) - (HALF as f32 / 2.0)) * 1e-5;
            flat.extend_from_slice(&[jitter, scale_b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap()
    };

    for &l2_first in &[true, false] {
        let order_label = if l2_first { "[L2, Dot]" } else { "[Dot, L2]" };
        let dir = TempStrDir::default();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(0.875, 1.0))], schema.clone()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        ds.append(
            RecordBatchIterator::new(vec![Ok(make_batch(0.875, 1.0))], schema.clone()),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let frag0 = ds.manifest.fragments[0].id as u32;
        let frag1 = ds.manifest.fragments[1].id as u32;
        let (l2_frag, dot_frag) = if l2_first {
            (frag0, frag1)
        } else {
            (frag1, frag0)
        };

        // 1. Build adaptive-L2 segment on `l2_frag` (uncommitted).
        let ivf_params = IvfBuildParams {
            num_partitions: Some(2),
            sample_rate: 256,
            max_iters: 20,
            ..Default::default()
        };
        let index_params = VectorIndexParams::with_ivf_rq_params(
            MetricType::Dot,
            ivf_params,
            RQBuildParams::new(4),
        );
        let seg_l2_meta = ds
            .create_index_builder(&["vector"], IndexType::Vector, &index_params)
            .name("vec_idx".to_string())
            .fragments(vec![l2_frag])
            .execute_uncommitted()
            .await
            .unwrap();
        let seg_l2_idx = ds
            .open_vector_index_from_metadata("vector", &seg_l2_meta, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            index_uses_dot_l2_assignment(seg_l2_idx.as_ref()),
            Some(true),
            "{order_label}: L2 segment must persist dot_l2_assignment=true"
        );

        // 2. Build Dot-only segment on disjoint `dot_frag` with IDENTICAL centroids + quantizer.
        let dot_uuid = Uuid::new_v4();
        let dot_dir = ds.indices_dir().join(dot_uuid.to_string());
        let mut dot_builder =
            crate::index::vector::builder::IvfIndexBuilder::<FlatIndex, RabitQuantizer>::new(
                ds.clone(),
                "vector".to_string(),
                dot_dir,
                DistanceType::Dot,
                create_owned_ivf_shuffler(2, dataset_format_version(&ds), None).unwrap(),
                None,
                None,
                (),
                None,
            )
            .unwrap();
        dot_builder
            .with_ivf(seg_l2_idx.ivf_model().clone())
            .with_quantizer(seg_l2_idx.quantizer().try_into().unwrap())
            .with_fragment_filter(vec![dot_frag]);
        let dot_summary = dot_builder.build().await.unwrap();
        let mut seg_dot_meta = seg_l2_meta.clone();
        seg_dot_meta.uuid = dot_uuid;
        seg_dot_meta.fragment_bitmap = Some(RoaringBitmap::from_iter([dot_frag]));
        seg_dot_meta.files = Some(dot_summary.files);

        // Commit the two segments in the requested order: [L2, Dot] or [Dot, L2].
        let ordered_metas = if l2_first {
            vec![seg_l2_meta.clone(), seg_dot_meta.clone()]
        } else {
            vec![seg_dot_meta.clone(), seg_l2_meta.clone()]
        };
        let txn = Transaction::new(
            ds.manifest.version,
            Operation::CreateIndex {
                new_indices: ordered_metas.clone(),
                removed_indices: vec![],
            },
            None,
        );
        ds = CommitBuilder::new(Arc::new(ds)).execute(txn).await.unwrap();

        // 3. Verify cold header-probe planning model AND RAM-cached IvfIndexState planning model
        //    both distinguish L2 vs Dot and agree with VectorSegmentModelRef::of_index.
        let cold_ds = Dataset::open(dir.as_str()).await.unwrap();
        let budget = Arc::new(PlanningModelByteBudget::default());
        let cold_0 = inspect_vector_segment_planning_model(
            &cold_ds,
            "vector",
            &ordered_metas[0],
            &budget,
            None,
        )
        .await
        .unwrap()
        .expect("cold planning model for segment 0");
        let cold_1 = inspect_vector_segment_planning_model(
            &cold_ds,
            "vector",
            &ordered_metas[1],
            &budget,
            None,
        )
        .await
        .unwrap()
        .expect("cold planning model for segment 1");
        assert!(
            !vector_models_match(&cold_0.model, &cold_1.model),
            "{order_label}: cold header probe must not treat L2 and Dot segments as matching"
        );
        assert!(
            !vector_models_share_merge_model(&cold_0.model, &cold_1.model),
            "{order_label}: cold header probe must not treat L2 and Dot segments as merge-compatible"
        );

        // Open both segments on `cold_ds` to populate RAM-resident `IvfIndexStateCacheKey`.
        let opened_0 = cold_ds
            .open_vector_index("vector", &ordered_metas[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let opened_1 = cold_ds
            .open_vector_index("vector", &ordered_metas[1].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let full_ref_0 = VectorSegmentModelRef::of_index(&ordered_metas[0], opened_0.as_ref());
        let full_ref_1 = VectorSegmentModelRef::of_index(&ordered_metas[1], opened_1.as_ref());
        assert!(vector_models_share_merge_model(&cold_0.model, &full_ref_0));
        assert!(vector_models_share_merge_model(&cold_1.model, &full_ref_1));
        assert!(!vector_models_match(&full_ref_0, &full_ref_1));
        assert!(!vector_models_share_merge_model(&full_ref_0, &full_ref_1));

        let warm_0 = inspect_vector_segment_planning_model(
            &cold_ds,
            "vector",
            &ordered_metas[0],
            &budget,
            None,
        )
        .await
        .unwrap()
        .expect("warm RAM-cached planning model for segment 0");
        let warm_1 = inspect_vector_segment_planning_model(
            &cold_ds,
            "vector",
            &ordered_metas[1],
            &budget,
            None,
        )
        .await
        .unwrap()
        .expect("warm RAM-cached planning model for segment 1");
        assert!(vector_models_share_merge_model(&warm_0.model, &full_ref_0));
        assert!(vector_models_share_merge_model(&warm_1.model, &full_ref_1));
        assert!(
            !vector_models_share_merge_model(&warm_0.model, &warm_1.model),
            "{order_label}: RAM-cached IvfIndexState planning_info must not treat L2 and Dot segments as merge-compatible"
        );

        // 4. Direct shared-model & reopened-policy validation must reject mixed sources in both orders.
        let ordered_indices = vec![opened_0.clone(), opened_1.clone()];
        let shared_err = validate_shared_vector_model(&ordered_indices, "test mixed merge")
            .unwrap_err()
            .to_string();
        assert!(
            shared_err.contains("do not share IVF dot L2 assignment policy"),
            "{order_label}: expected shared-model assignment policy error, got: {shared_err}"
        );
        let ordered_sources = vec![
            ExistingIndex::unfiltered(opened_0.clone(), ordered_metas[0].results_are_row_addrs()),
            ExistingIndex::unfiltered(opened_1.clone(), ordered_metas[1].results_are_row_addrs()),
        ];
        let reopen_err = resolve_reopened_dot_l2_assignment(
            opened_0.ivf_model().centroids_array(),
            &ordered_sources,
        )
        .unwrap_err()
        .to_string();
        assert!(
            reopen_err.contains("do not share IVF dot L2 assignment policy"),
            "{order_label}: expected reopened assignment policy error, got: {reopen_err}"
        );

        // 5. Ordinary fixed merge must error; default optimize must keep both segments separate
        //    without losing either segment's assignment provenance.
        let fixed_err = ds
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            fixed_err.contains("do not share IVF dot L2 assignment policy"),
            "{order_label}: fixed merge must reject mixed assignment policies, got: {fixed_err}"
        );

        ds.optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let after_default = ds.load_indices_by_name("vec_idx").await.unwrap();
        assert_eq!(
            after_default.len(),
            2,
            "{order_label}: default optimize must keep mixed-policy segments separate"
        );
        let l2_after = ds
            .open_vector_index("vector", &seg_l2_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let dot_after = ds
            .open_vector_index("vector", &seg_dot_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(index_uses_dot_l2_assignment(l2_after.as_ref()), Some(true));
        assert_eq!(
            index_uses_dot_l2_assignment(dot_after.as_ref()),
            Some(false)
        );

        // 6. Overlay refresh with disjoint fragment coverage: commit a vector overlay on `l2_frag`
        //    and verify BOTH `refresh_merge` AND `OptimizeOptions::merge(2)` reject mixed policies
        //    (preventing Dot-last from silently overwriting L2 coverage), while default optimize
        //    keeps the segments separate and preserves L2 provenance.
        let overlay_addr = u64::from(lance_core::utils::address::RowAddress::new_from_parts(
            l2_frag, 0,
        ));
        let mut overlay = ds
            .get_fragment(l2_frag as usize)
            .unwrap()
            .write_overlay(&ds.schema().project(&["vector"]).unwrap())
            .await
            .unwrap();
        let overlay_vec = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.875_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            DIM as i32,
        )
        .unwrap();
        overlay
            .write_batch(
                &RecordBatch::try_from_iter([
                    (
                        ROW_ADDR,
                        Arc::new(UInt64Array::from(vec![overlay_addr])) as arrow_array::ArrayRef,
                    ),
                    ("vector", Arc::new(overlay_vec) as arrow_array::ArrayRef),
                ])
                .unwrap(),
            )
            .await
            .unwrap();
        let overlay_tx = Transaction::new_from_version(
            ds.version_id(),
            Operation::DataOverlay {
                groups: vec![overlay.finish().await.unwrap().unwrap()],
            },
        );
        ds = CommitBuilder::new(Arc::new(ds))
            .execute(overlay_tx)
            .await
            .unwrap();

        let live_coverage = RoaringBitmap::from_iter([frag0, frag1]);
        let refresh_err = crate::index::vector::merge::refresh_merge(
            &ds,
            &ordered_metas,
            &live_coverage,
            &OptimizeOptions::merge(2),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            refresh_err.contains("do not share IVF dot L2 assignment policy"),
            "{order_label}: refresh_merge must reject mixed policies on overlay refresh, got: {refresh_err}"
        );

        let overlay_fixed_err = ds
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            overlay_fixed_err.contains("do not share IVF dot L2 assignment policy"),
            "{order_label}: OptimizeOptions::merge(2) must reject mixed policies after overlay, got: {overlay_fixed_err}"
        );

        ds.optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let after_overlay_default = ds.load_indices_by_name("vec_idx").await.unwrap();
        assert_eq!(
            after_overlay_default.len(),
            2,
            "{order_label}: default optimize with overlay must keep mixed-policy segments separate"
        );
        let l2_after_overlay = ds
            .open_vector_index("vector", &seg_l2_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            index_uses_dot_l2_assignment(l2_after_overlay.as_ref()),
            Some(true),
            "{order_label}: L2 segment provenance must survive overlay default optimize"
        );

        // 7. Rebalancing append with new unindexed fragment must keep the older differing-policy
        //    segment separate and only follow the newest segment's policy.
        ds.append(
            RecordBatchIterator::new(vec![Ok(make_batch(0.875, 1.0))], schema.clone()),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut rebal_opts = OptimizeOptions::append();
        rebal_opts.enable_partition_rebalancing = true;
        ds.optimize_indices(&rebal_opts).await.unwrap();
        let after_rebal = ds.load_indices_by_name("vec_idx").await.unwrap();
        assert!(
            after_rebal.len() >= 2,
            "{order_label}: rebalancing append must not collapse mixed-policy segments into one"
        );
        let oldest_seg = &after_rebal[0];
        let oldest_idx = ds
            .open_vector_index("vector", &oldest_seg.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            index_uses_dot_l2_assignment(oldest_idx.as_ref()),
            Some(l2_first),
            "{order_label}: oldest segment must remain untouched with its original policy"
        );
        let newest_seg = after_rebal.last().unwrap();
        let newest_idx = ds
            .open_vector_index("vector", &newest_seg.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            index_uses_dot_l2_assignment(newest_idx.as_ref()),
            Some(!l2_first),
            "{order_label}: newest segment must preserve the trailing segment's policy"
        );

        // 8. Descriptor compatibility (both cold Tier-1 header probe and warm Tier-0
        //    RAM-cached IvfIndexState), size-tier planning (`segment_size_ratio`), and
        //    explicit consolidation (`OptimizeOptions::consolidate_selected`) must all
        //    classify mixed-policy segments as `QueryCompatibleModelsDiffer` in both
        //    `[L2, Dot]` and `[Dot, L2]` orders!
        use crate::index::frag_reuse::OpenPurpose;
        use crate::index::vector::ivf::VectorSegmentCompatibility;
        use crate::index::vector::ivf::descriptor::{
            check_vector_descriptors_compatibility, descriptors_share_merge_model,
            probe_vector_segment_descriptor, trailing_shared_model_segments_from_descriptors,
        };
        let desc_cold_ds = Dataset::open(dir.as_str()).await.unwrap();
        let cold_desc_0 = probe_vector_segment_descriptor(
            &desc_cold_ds,
            "vector",
            &ordered_metas[0],
            None,
            OpenPurpose::Maintenance,
        )
        .await
        .unwrap();
        let cold_desc_1 = probe_vector_segment_descriptor(
            &desc_cold_ds,
            "vector",
            &ordered_metas[1],
            None,
            OpenPurpose::Maintenance,
        )
        .await
        .unwrap();
        assert_eq!(
            check_vector_descriptors_compatibility(
                &desc_cold_ds,
                &[&cold_desc_0, &cold_desc_1],
                "test cold descriptor compatibility",
            )
            .await
            .unwrap(),
            VectorSegmentCompatibility::QueryCompatibleModelsDiffer,
            "{order_label}: cold Tier-1 descriptor probe must classify [L2, Dot]/[Dot, L2] as QueryCompatibleModelsDiffer"
        );
        assert!(
            !descriptors_share_merge_model(
                &desc_cold_ds,
                (&ordered_metas[0], &cold_desc_0),
                (&ordered_metas[1], &cold_desc_1),
            )
            .await
            .unwrap(),
            "{order_label}: cold Tier-1 descriptors must not share merge model"
        );
        assert_eq!(
            trailing_shared_model_segments_from_descriptors(
                &desc_cold_ds,
                &[
                    (&ordered_metas[0], &cold_desc_0),
                    (&ordered_metas[1], &cold_desc_1),
                ],
            )
            .await
            .unwrap(),
            1,
            "{order_label}: trailing shared-model run over mixed descriptors must stop at 1"
        );

        // Warm Tier-0 RAM-resident `IvfIndexStateCacheKey` descriptor probe:
        let _ = desc_cold_ds
            .open_vector_index_from_metadata("vector", &ordered_metas[0], &NoOpMetricsCollector)
            .await
            .unwrap();
        let _ = desc_cold_ds
            .open_vector_index_from_metadata("vector", &ordered_metas[1], &NoOpMetricsCollector)
            .await
            .unwrap();
        let warm_desc_0 = probe_vector_segment_descriptor(
            &desc_cold_ds,
            "vector",
            &ordered_metas[0],
            None,
            OpenPurpose::Maintenance,
        )
        .await
        .unwrap();
        let warm_desc_1 = probe_vector_segment_descriptor(
            &desc_cold_ds,
            "vector",
            &ordered_metas[1],
            None,
            OpenPurpose::Maintenance,
        )
        .await
        .unwrap();
        assert_eq!(
            check_vector_descriptors_compatibility(
                &desc_cold_ds,
                &[&warm_desc_0, &warm_desc_1],
                "test warm descriptor compatibility",
            )
            .await
            .unwrap(),
            VectorSegmentCompatibility::QueryCompatibleModelsDiffer,
            "{order_label}: warm Tier-0 descriptor probe must classify mixed policies as QueryCompatibleModelsDiffer"
        );

        // Size-tier planning (`segment_size_ratio = 2.0`) over two equal-sized
        // mixed-policy segments must NOT merge across the policy boundary.
        let tier_dir = TempStrDir::default();
        let mut tier_ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(0.875, 1.0))], schema.clone()),
            tier_dir.as_str(),
            None,
        )
        .await
        .unwrap();
        tier_ds
            .append(
                RecordBatchIterator::new(vec![Ok(make_batch(0.875, 1.0))], schema.clone()),
                Some(WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let tf0 = tier_ds.manifest.fragments[0].id as u32;
        let tf1 = tier_ds.manifest.fragments[1].id as u32;
        let (tl2_frag, tdot_frag) = if l2_first { (tf0, tf1) } else { (tf1, tf0) };
        let t_l2_meta = tier_ds
            .create_index_builder(&["vector"], IndexType::Vector, &index_params)
            .name("vec_idx".to_string())
            .fragments(vec![tl2_frag])
            .execute_uncommitted()
            .await
            .unwrap();
        let t_l2_idx = tier_ds
            .open_vector_index_from_metadata("vector", &t_l2_meta, &NoOpMetricsCollector)
            .await
            .unwrap();
        let t_dot_uuid = Uuid::new_v4();
        let t_dot_dir = tier_ds.indices_dir().join(t_dot_uuid.to_string());
        let mut t_dot_builder =
            crate::index::vector::builder::IvfIndexBuilder::<FlatIndex, RabitQuantizer>::new(
                tier_ds.clone(),
                "vector".to_string(),
                t_dot_dir,
                DistanceType::Dot,
                create_owned_ivf_shuffler(2, dataset_format_version(&tier_ds), None).unwrap(),
                None,
                None,
                (),
                None,
            )
            .unwrap();
        t_dot_builder
            .with_ivf(t_l2_idx.ivf_model().clone())
            .with_quantizer(t_l2_idx.quantizer().try_into().unwrap())
            .with_fragment_filter(vec![tdot_frag]);
        let t_dot_summary = t_dot_builder.build().await.unwrap();
        let mut t_dot_meta = t_l2_meta.clone();
        t_dot_meta.uuid = t_dot_uuid;
        t_dot_meta.fragment_bitmap = Some(RoaringBitmap::from_iter([tdot_frag]));
        t_dot_meta.files = Some(t_dot_summary.files);
        let t_ordered = if l2_first {
            vec![t_l2_meta.clone(), t_dot_meta.clone()]
        } else {
            vec![t_dot_meta.clone(), t_l2_meta.clone()]
        };
        let t_txn = Transaction::new(
            tier_ds.manifest.version,
            Operation::CreateIndex {
                new_indices: t_ordered.clone(),
                removed_indices: vec![],
            },
            None,
        );
        tier_ds = CommitBuilder::new(Arc::new(tier_ds))
            .execute(t_txn)
            .await
            .unwrap();

        let mut tier_opts = OptimizeOptions::default();
        tier_opts.segment_size_ratio = Some(2.0);
        tier_ds.optimize_indices(&tier_opts).await.unwrap();
        let after_tier = tier_ds.load_indices_by_name("vec_idx").await.unwrap();
        assert_eq!(
            after_tier.len(),
            2,
            "{order_label}: size-tier optimize must keep mixed-policy segments separate"
        );
        let t_l2_after = tier_ds
            .open_vector_index("vector", &t_l2_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let t_dot_after = tier_ds
            .open_vector_index("vector", &t_dot_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            index_uses_dot_l2_assignment(t_l2_after.as_ref()),
            Some(true)
        );
        assert_eq!(
            index_uses_dot_l2_assignment(t_dot_after.as_ref()),
            Some(false)
        );

        // Explicit consolidation (`OptimizeOptions::consolidate_selected`) over both mixed
        // segments must NOT treat them as `SharedModel` (which would silently reuse the
        // newest segment's Dot policy on `[L2, Dot]`); instead it retrains a fresh adaptive
        // model on the combined `{0.875, 1.0}` rows -> `dot_l2_assignment == true` in BOTH orders!
        let consolidate_opts = OptimizeOptions::consolidate_selected(
            "vec_idx",
            vec![t_ordered[0].uuid, t_ordered[1].uuid],
        );
        let consolidate_plan =
            crate::index::optimize::plan_optimize_indices(&tier_ds, &consolidate_opts)
                .await
                .unwrap();
        assert!(
            !consolidate_plan.tasks.is_empty(),
            "{order_label}: explicit consolidation plan must emit tasks"
        );
        assert_ne!(
            consolidate_plan.tasks[0].reference.uuid, t_ordered[1].uuid,
            "{order_label}: consolidation of mixed-policy segments must retrain a fresh model instead of reusing newest"
        );
        tier_ds.optimize_indices(&consolidate_opts).await.unwrap();
        let after_consolidate = tier_ds.load_indices_by_name("vec_idx").await.unwrap();
        assert_eq!(
            after_consolidate.len(),
            1,
            "{order_label}: explicit consolidation must produce 1 retrained segment"
        );
        let consolidated_idx = tier_ds
            .open_vector_index("vector", &after_consolidate[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            index_uses_dot_l2_assignment(consolidated_idx.as_ref()),
            Some(true),
            "{order_label}: explicit consolidation of mixed-policy high-CV segments must retrain (L2), never silently reuse Dot"
        );
    }
}

#[tokio::test]
async fn test_streaming_replay_preserves_exact_sampling_schedule_no_crossover() {
    use crate::index::vector::ivf::{TEST_STREAMING_DOT_ADAPTIVE_SEED, streaming_step_seed};
    use crate::index::vector::utils::sample_unseen_training_data_with_seed;
    use roaring::RoaringTreemap;
    use tokio::sync::Mutex;

    // 2,048 rows: 4 elevated norm-2 vectors (rows 0..4) + 2,044 unit vectors.
    //  - 1 elevated row in 512/520 rows => CV ~= 0.0441 > 0.04 (speculates L2)
    //  - 1 elevated row in 1024/1040 rows => CV ~= 0.0312 <= 0.04 (triggers Dot replay)
    //  - 0 elevated rows in 512/520 rows => CV = 0.0 <= 0.04 (speculates Dot)
    //  - >=2 elevated rows in 1024/1040 rows => CV >= 0.0441 > 0.04 (triggers L2 replay)
    // Because both standard streaming (k=256) and nullable/fragment-filtered
    // coreset streaming (k=260) reuse the exact same per-step RNG seed across
    // Pass 1 and Pass 2, Pass 2 replays the bit-identical training sample and
    // cannot cross over to a different CV regime.
    const DIM: usize = 16;
    const TOTAL: usize = 2_048;
    const ELEVATED: usize = 4;

    let mut flat = Vec::with_capacity(TOTAL * DIM);
    for i in 0..TOTAL {
        let norm = if i < ELEVATED { 2.0_f32 } else { 1.0_f32 };
        let coord = 0.25_f32 * norm;
        for d in 0..DIM {
            flat.push(if ((i >> d) & 1) == 0 { coord } else { -coord });
        }
    }
    let fsl =
        FixedSizeListArray::try_new_from_values(Float32Array::from(flat), DIM as i32).unwrap();
    let schema_nullable = Arc::new(Schema::new(vec![Field::new(
        "vector",
        fsl.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema_nullable.clone(), vec![Arc::new(fsl)]).unwrap();
    let dir = TempStrDir::default();
    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema_nullable),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();

    // Helper: inspect the exact 2-step draw produced by a pass_seed and verify
    // replaying the same seed reproduces bit-identical step arrays.
    let inspect_two_step_seed = |ds: &Dataset, k: usize, pass_seed: u64| {
        let ds = ds.clone();
        async move {
            let step_size = k * 2;
            let requested = k * 4;
            let draw_once = || {
                let ds = ds.clone();
                async move {
                    let drawn = Arc::new(Mutex::new(RoaringTreemap::new()));
                    let max1 = (step_size as u128 * TOTAL as u128 / requested as u128) as usize;
                    let s1 = sample_unseen_training_data_with_seed(
                        &ds,
                        "vector",
                        step_size,
                        None,
                        drawn.clone(),
                        max1,
                        Some(streaming_step_seed(pass_seed, 1)),
                    )
                    .await
                    .unwrap();
                    let s2 = sample_unseen_training_data_with_seed(
                        &ds,
                        "vector",
                        step_size,
                        None,
                        drawn,
                        TOTAL,
                        Some(streaming_step_seed(pass_seed, 2)),
                    )
                    .await
                    .unwrap();
                    (s1, s2)
                }
            };
            let (a1, a2) = draw_once().await;
            let step1_l2 = should_use_dot_adaptive_l2(compute_vector_norm_cv(&a1));
            let combined = arrow::compute::concat(&[&a1 as &dyn Array, &a2 as &dyn Array])
                .unwrap()
                .as_fixed_size_list()
                .clone();
            let full_l2 = should_use_dot_adaptive_l2(compute_vector_norm_cv(&combined));
            (step1_l2, full_l2, a1, a2)
        }
    };

    for &(label, k, is_coreset) in &[
        ("standard_streaming_k256", 256usize, false),
        ("nullable_coreset_k260", 260usize, true),
    ] {
        let mut seed_l2_to_dot = None;
        let mut seed_dot_to_l2 = None;
        for candidate in 0u64..256 {
            let (step1_l2, full_l2, a1, a2) = inspect_two_step_seed(&ds, k, candidate).await;
            if step1_l2 && !full_l2 && seed_l2_to_dot.is_none() {
                // Confirm exact bit-for-bit replay reproducibility for this seed.
                let (_, _, b1, b2) = inspect_two_step_seed(&ds, k, candidate).await;
                assert_eq!(a1.to_data(), b1.to_data());
                assert_eq!(a2.to_data(), b2.to_data());
                seed_l2_to_dot = Some(candidate);
            } else if !step1_l2 && full_l2 && seed_dot_to_l2.is_none() {
                let (_, _, b1, b2) = inspect_two_step_seed(&ds, k, candidate).await;
                assert_eq!(a1.to_data(), b1.to_data());
                assert_eq!(a2.to_data(), b2.to_data());
                seed_dot_to_l2 = Some(candidate);
            }
            if seed_l2_to_dot.is_some() && seed_dot_to_l2.is_some() {
                break;
            }
        }
        let seed_l2_to_dot = seed_l2_to_dot.expect("expected L2->Dot replay crossover seed");
        let seed_dot_to_l2 = seed_dot_to_l2.expect("expected Dot->L2 replay crossover seed");

        let mut ivf = IvfBuildParams::new(k);
        ivf.sample_rate = 4;
        ivf.streaming_sample_rate = Some(2);
        ivf.streaming_refine_passes = 0;
        ivf.max_iters = 2;

        for &(dir_label, seed, expected_l2) in &[
            ("L2_spec_to_Dot_replay", seed_l2_to_dot, false),
            ("Dot_spec_to_L2_replay", seed_dot_to_l2, true),
        ] {
            let rows_slot = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let (_model, used_l2) = TEST_STREAMING_DOT_ADAPTIVE_SEED
                .scope(seed, async {
                    TEST_STREAMING_CORESET_ROWS_REQUESTED
                        .scope(rows_slot.clone(), async {
                            build_ivf_model_with_options_and_dot_policy(
                                &ds,
                                "vector",
                                DIM,
                                MetricType::Dot,
                                &ivf,
                                None,
                                lance_index::progress::noop_progress(),
                                IvfTraining::IndexBuild {
                                    f32_l2: F32L2Kernel::Standard,
                                    dot_adaptive_l2: true,
                                },
                            )
                            .await
                        })
                        .await
                })
                .await
                .unwrap();
            assert_eq!(
                used_l2, expected_l2,
                "{label}/{dir_label} (seed={seed}): expected dot_l2={expected_l2}"
            );
            if is_coreset {
                assert_eq!(
                    rows_slot.load(std::sync::atomic::Ordering::Relaxed),
                    k * 4 * 2,
                    "{label}/{dir_label}: coreset replay must draw exact 2 passes of {} rows",
                    k * 4
                );
            }
        }
    }
}
