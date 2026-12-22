// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[tokio::test]
async fn test_commit_index_segments_allows_metric_change_on_full_replacement() {
    let test_dir = TempStrDir::default();
    let (schema, batches) = make_two_fragment_batches();
    let dataset_uri = format!("{}/full_replacement_metric_change", test_dir.as_str());
    let mut dataset = write_dataset_from_batches(&dataset_uri, schema, batches).await;

    let fragments = dataset.get_fragments();
    assert!(fragments.len() >= 2);
    let all_fragment_ids = fragments.iter().map(|f| f.id() as u32).collect::<Vec<_>>();
    let l2_segment = build_ivf_flat_segment(
        &mut dataset,
        DistanceType::L2,
        vec![fragments[0].id() as u32],
    )
    .await;
    let original_fingerprint = CoarseQuantizerFingerprint::from_metadata(&l2_segment).unwrap();
    dataset
        .commit_existing_index_segments("vector_idx", "vector", vec![l2_segment])
        .await
        .unwrap();

    // A new metric is valid when no old segment remains in the index.
    let cosine_segment =
        build_ivf_flat_segment(&mut dataset, DistanceType::Cosine, all_fragment_ids).await;
    dataset
        .commit_existing_index_segments("vector_idx", "vector", vec![cosine_segment])
        .await
        .unwrap();
    let dataset = Dataset::open(&dataset_uri).await.unwrap();
    let indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(indices.len(), 1);
    let index = dataset
        .open_vector_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(index.metric_type(), DistanceType::Cosine);
    let fingerprint = CoarseQuantizerFingerprint::from_metadata(&indices[0]).unwrap();
    assert_ne!(fingerprint, original_fingerprint);
    assert_eq!(
        Some(fingerprint),
        CoarseQuantizerFingerprint::from_model(index.ivf_model(), index.metric_type())
    );

    let query = Float32Array::from(vec![0.5; TWO_FRAG_DIM]);
    let gt = ground_truth(&dataset, "vector", &query, 10, DistanceType::Cosine).await;
    let result = dataset
        .scan()
        .nearest("vector", &query, 10)
        .unwrap()
        .minimum_nprobes(TWO_FRAG_NUM_PARTITIONS)
        .maximum_nprobes(TWO_FRAG_NUM_PARTITIONS)
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let rows = result[ROW_ID].as_primitive::<UInt64Type>();
    assert_eq!(rows.len(), 10);
    assert!(rows.values().iter().all(|row| gt.contains(row)));
}
