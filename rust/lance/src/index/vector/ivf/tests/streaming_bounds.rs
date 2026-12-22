// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow_array::{RecordBatch, RecordBatchIterator, StructArray};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema};

#[test]
fn test_auto_streaming_ivf_params_thresholds() {
    let params_64 = IvfBuildParams::new(64);
    let params_512 = IvfBuildParams::new(512);
    let params_366k = IvfBuildParams::new(366_210);

    // Uncapped 64 GiB host: 512p x 256 x 256d f32 = 128 MiB <= 8 GiB -> None.
    assert!(
        auto_streaming_ivf_params(
            &params_512,
            800_000,
            256,
            &DataType::Float32,
            MetricType::L2,
            true,
            Some(64 * 1024 * 1024 * 1024),
        )
        .is_none()
    );

    // 384 MiB cgroup: 64p (16 MiB <= 48 MiB) stays non-streaming; 512p (128 MiB > 48 MiB) streams.
    let limit_384m = Some(384 * 1024 * 1024);
    assert!(
        auto_streaming_ivf_params(
            &params_64,
            800_000,
            256,
            &DataType::Float32,
            MetricType::L2,
            true,
            limit_384m,
        )
        .is_none()
    );
    let auto_512 = auto_streaming_ivf_params(
        &params_512,
        800_000,
        256,
        &DataType::Float32,
        MetricType::L2,
        true,
        limit_384m,
    )
    .expect("512p in 384 MiB should auto-enable streaming");
    assert_eq!(auto_512.streaming_sample_rate, Some(32));
    assert_eq!(auto_512.streaming_coreset_rate, Some(32));

    // Small dataset (10K rows = 10 MiB <= 48 MiB) does not needlessly stream.
    assert!(
        auto_streaming_ivf_params(
            &params_512,
            10_000,
            256,
            &DataType::Float32,
            MetricType::L2,
            true,
            limit_384m,
        )
        .is_none()
    );

    // 256 GiB host @ 366,210p x 384d f32 (134.1 GiB nominal > 32 GiB budget) auto-streams.
    let auto_366k = auto_streaming_ivf_params(
        &params_366k,
        1_500_000_000,
        384,
        &DataType::Float32,
        MetricType::L2,
        true,
        Some(256 * 1024 * 1024 * 1024),
    )
    .expect("366Kp on 256 GiB host should auto-enable streaming");
    assert_eq!(auto_366k.streaming_sample_rate, Some(20));
    assert_eq!(auto_366k.streaming_coreset_rate, Some(20));

    // Caller-supplied streaming_sample_rate is never overridden.
    let mut explicit = params_512.clone();
    explicit.streaming_sample_rate = Some(16);
    assert!(
        auto_streaming_ivf_params(
            &explicit,
            800_000,
            256,
            &DataType::Float32,
            MetricType::L2,
            true,
            limit_384m,
        )
        .is_none()
    );
}

#[tokio::test]
async fn test_fixed_ivf_sampler_nested_path_and_element_nulls() {
    let dim = 2i32;
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));

    // Case A: Non-null nested struct with non-null FSL column, where row 1 has a null element.
    let vec_field = Arc::new(Field::new(
        "embedding",
        DataType::FixedSizeList(item_field.clone(), dim),
        false,
    ));
    let fsl_elem_null = FixedSizeListArray::try_new(
        item_field.clone(),
        dim,
        Arc::new(Float32Array::from(vec![
            Some(1.0),
            Some(2.0), // row 0 valid
            Some(3.0),
            None, // row 1 inner null -> excluded
            Some(5.0),
            Some(6.0), // row 2 valid
            Some(7.0),
            Some(8.0), // row 3 valid
        ])),
        None,
    )
    .unwrap();
    let struct_non_null = StructArray::try_new(
        Fields::from(vec![vec_field.clone()]),
        vec![Arc::new(fsl_elem_null) as ArrayRef],
        None,
    )
    .unwrap();
    let schema_a = Arc::new(ArrowSchema::new(vec![Field::new(
        "data",
        struct_non_null.data_type().clone(),
        false,
    )]));
    let batch_a = RecordBatch::try_new(schema_a.clone(), vec![Arc::new(struct_non_null)]).unwrap();
    let ds_a = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch_a)], schema_a),
        "memory://fixed_sampler_nested_elem_null",
        None,
    )
    .await
    .unwrap();

    let sampler_a = FixedIvfTrainingSampler::try_new(&ds_a, "data.embedding")
        .unwrap()
        .expect("non-null nested struct + non-null FSL should use FixedIvfTrainingSampler");
    let (sampled_a, _) = sampler_a
        .sample_ranges(&[0..4], MetricType::L2)
        .await
        .unwrap();
    assert_eq!(sampled_a.len(), 3);
    assert_eq!(
        sampled_a.values().as_primitive::<Float32Type>().values(),
        &[1.0, 2.0, 5.0, 6.0, 7.0, 8.0]
    );

    // Case B: Nullable parent struct with finite child values where row 1 parent is null.
    let fsl_finite = FixedSizeListArray::try_new(
        item_field,
        dim,
        Arc::new(Float32Array::from(vec![
            10.0, 11.0, 99.0, 99.0, 30.0, 31.0, 40.0, 41.0,
        ])),
        None,
    )
    .unwrap();
    let struct_nullable = StructArray::try_new(
        Fields::from(vec![vec_field]),
        vec![Arc::new(fsl_finite) as ArrayRef],
        Some(NullBuffer::from(vec![true, false, true, true])),
    )
    .unwrap();
    let schema_b = Arc::new(ArrowSchema::new(vec![Field::new(
        "data",
        struct_nullable.data_type().clone(),
        true,
    )]));
    let batch_b = RecordBatch::try_new(schema_b.clone(), vec![Arc::new(struct_nullable)]).unwrap();
    let ds_b = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch_b)], schema_b),
        "memory://fixed_sampler_nullable_parent",
        None,
    )
    .await
    .unwrap();

    // `try_new` must detect the nullable ancestor struct and defer to nullable chunk sampling.
    assert!(
        FixedIvfTrainingSampler::try_new(&ds_b, "data.embedding")
            .unwrap()
            .is_none()
    );
    // And even if sample_ranges is called directly on a nullable-parent column, null parent rows are excluded.
    let direct_sampler = FixedIvfTrainingSampler {
        dataset: &ds_b,
        column: "data.embedding",
        vector_type: ds_b.schema().field("data.embedding").unwrap().data_type(),
        projection: Arc::new(ds_b.schema().project(&["data.embedding"]).unwrap()),
        byte_width: (dim as usize) * std::mem::size_of::<f32>(),
    };
    let (sampled_b, _) = direct_sampler
        .sample_ranges(&[0..4], MetricType::L2)
        .await
        .unwrap();
    assert_eq!(sampled_b.len(), 3);
    assert_eq!(
        sampled_b.values().as_primitive::<Float32Type>().values(),
        &[10.0, 11.0, 30.0, 31.0, 40.0, 41.0]
    );
}

#[tokio::test]
async fn test_streaming_ivf_small_k_accumulates_distinct_rows_and_handles_short_steps() {
    let dim = 4i32;
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "vec",
        DataType::FixedSizeList(item_field.clone(), dim),
        false,
    )]));

    let build_dataset = |uri: &str, total_rows: usize, valid_rows: usize| {
        let schema = schema.clone();
        let item_field = item_field.clone();
        let uri = uri.to_string();
        async move {
            let mut vals = Vec::with_capacity(total_rows * dim as usize);
            // Interleave finite and NaN rows evenly so each half of the dataset
            // gets roughly half the valid rows (160 per step for valid_rows=320).
            for r in 0..total_rows {
                let is_valid = (r * valid_rows) / total_rows < ((r + 1) * valid_rows) / total_rows;
                for d in 0..dim as usize {
                    if is_valid {
                        vals.push((r as f32) * 0.1 + d as f32);
                    } else {
                        vals.push(f32::NAN);
                    }
                }
            }
            let fsl = FixedSizeListArray::try_new(
                item_field,
                dim,
                Arc::new(Float32Array::from(vals)),
                None,
            )
            .unwrap();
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

    // Case 1: k=256, 512 total rows with 320 distinct finite rows split across 2 steps
    // (each step gets <= 256 total rows -> ~160 finite rows < 256, cumulative = 320 >= 256).
    let ds_320 = build_dataset("memory://streaming_small_k_320", 512, 320).await;
    let mut params = IvfBuildParams::new(256);
    params.sample_rate = 2;
    params.streaming_sample_rate = Some(1);
    params.max_iters = 5;
    let model = build_ivf_model(
        &ds_320,
        "vec",
        dim as usize,
        MetricType::L2,
        &params,
        None,
        noop_progress(),
    )
    .await
    .expect("two steps accumulating 320 distinct valid rows must initialize 256 centroids");
    assert_eq!(model.num_partitions(), 256);
    let centroid_vals = model
        .centroids_array()
        .unwrap()
        .values()
        .as_primitive::<Float32Type>()
        .values();
    assert!(centroid_vals.iter().all(|v| v.is_finite()));

    // Case 2: k=256, 512 total rows with only 255 finite rows -> must error cleanly.
    let ds_255 = build_dataset("memory://streaming_small_k_255", 512, 255).await;
    let err = build_ivf_model(
        &ds_255,
        "vec",
        dim as usize,
        MetricType::L2,
        &params,
        None,
        noop_progress(),
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("Not enough training vectors"),
        "unexpected error: {err}"
    );

    // Case 3: Post-init short step when total_sample_rate=4, streaming_sample_rate=1
    // over 1,024 rows where only 350 are finite -> step 1/2 initialize centroids, later steps
    // are short (< 256 finite rows) and must consume budget & finish with valid centroids.
    let ds_short_tail = build_dataset("memory://streaming_small_k_short_tail", 1024, 350).await;
    let mut params_tail = IvfBuildParams::new(256);
    params_tail.sample_rate = 4;
    params_tail.streaming_sample_rate = Some(1);
    params_tail.max_iters = 5;
    let tail_model = build_ivf_model(
        &ds_short_tail,
        "vec",
        dim as usize,
        MetricType::L2,
        &params_tail,
        None,
        noop_progress(),
    )
    .await
    .expect("post-init short steps must keep existing centroids and terminate");
    assert_eq!(tail_model.num_partitions(), 256);

    // Case 4: retrain=true with supplied seed centroids must still accumulate
    // distinct valid rows before running k-means (never silently returning
    // untouched seeds when individual steps are short or total rows < k).
    let seed_centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![-1000.0f32; 256 * dim as usize]),
            dim,
        )
        .unwrap(),
    );
    let mut retrain_params = IvfBuildParams::new(256);
    retrain_params.sample_rate = 2;
    retrain_params.streaming_sample_rate = Some(1);
    retrain_params.max_iters = 5;
    retrain_params.retrain = true;
    retrain_params.centroids = Some(seed_centroids);

    let retrained = build_ivf_model(
        &ds_320,
        "vec",
        dim as usize,
        MetricType::L2,
        &retrain_params,
        None,
        noop_progress(),
    )
    .await
    .expect("retrain=true with 320 valid rows across 2 steps must train and update centroids");
    let retrained_vals = retrained
        .centroids_array()
        .unwrap()
        .values()
        .as_primitive::<Float32Type>()
        .values();
    assert!(
        retrained_vals.iter().any(|&v| (v - (-1000.0)).abs() > 1.0),
        "retrain=true must update centroids rather than returning untouched seeds"
    );

    let retrain_err = build_ivf_model(
        &ds_255,
        "vec",
        dim as usize,
        MetricType::L2,
        &retrain_params,
        None,
        noop_progress(),
    )
    .await
    .unwrap_err();
    assert!(
        retrain_err
            .to_string()
            .contains("Not enough training vectors"),
        "retrain=true with only 255 valid rows must error, got: {retrain_err}"
    );
}
