// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow_select::concat::concat_batches;
use lance_index::vector::hnsw::builder::HnswBuildParams;

#[tokio::test]
async fn test_partition_reader_without_vectors_skips_vector_and_hnsw_loads() {
    const ROWS: usize = 256;
    const DIM: usize = 256;
    let dir = TempStrDir::default();
    let (mut dataset, _) =
        generate_f32_test_dataset_with_shape(dir.as_str(), ROWS, DIM, 0.0..1.0).await;
    let params = VectorIndexParams::with_ivf_hnsw_sq_params(
        DistanceType::L2,
        IvfBuildParams::new(1),
        HnswBuildParams::default(),
        SQBuildParams::default(),
    );
    dataset
        .create_index(&["vector"], IndexType::IvfHnswSq, None, &params, true)
        .await
        .unwrap();
    dataset.delete("_rowid < 8").await.unwrap();
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;

    // Cold read with_vector=false must skip loading vector/code columns and the HNSW graph.
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(index.supports_row_id_only_partition_reader());
    let _ = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental();
    let id_metrics = LocalMetricsCollector::default();
    let id_batches = index
        .partition_reader(0, false, &id_metrics)
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let id_only_bytes = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental()
        .read_bytes;
    assert_eq!(id_metrics.index_cache_hits(), 0);
    assert_eq!(id_metrics.index_cache_misses(), 0);

    // Compare against cold read with_vector=true.
    dataset.index_cache.clear().await;
    let full_metrics = LocalMetricsCollector::default();
    let full_batches = index
        .partition_reader(0, true, &full_metrics)
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let full_bytes = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental()
        .read_bytes;
    assert!(
        id_only_bytes < full_bytes,
        "expected row-ID-only read ({id_only_bytes} B) to read less than full partition load ({full_bytes} B)"
    );

    let full_schema = full_batches[0].schema();
    let expected_schema = Arc::new(
        full_schema
            .project(&[full_schema.index_of(ROW_ID).unwrap()])
            .unwrap(),
    );
    assert_eq!(id_batches[0].schema(), expected_schema);
    let expected_ids = concat_batches(&full_schema, &full_batches).unwrap();
    let expected_ids = expected_ids[ROW_ID].as_primitive::<UInt64Type>();
    let actual_ids = concat_batches(&expected_schema, &id_batches).unwrap();
    let actual_ids = actual_ids[ROW_ID].as_primitive::<UInt64Type>();
    assert_eq!(actual_ids, expected_ids);
}

#[tokio::test]
async fn test_partition_reader_without_vectors_matches_full_after_frag_reuse() {
    const ROWS_PER_WRITE: usize = 64;
    const DIM: usize = 64;
    let dir = TempStrDir::default();
    let (mut dataset, _) =
        generate_f32_test_dataset_with_shape(dir.as_str(), ROWS_PER_WRITE, DIM, 0.0..1.0).await;
    let second = dataset.scan().try_into_batch().await.unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(second.clone())], second.schema());
    dataset.append(reader, None).await.unwrap();

    let params = VectorIndexParams::ivf_hnsw(
        DistanceType::L2,
        IvfBuildParams::new(1),
        HnswBuildParams::default(),
    );
    dataset
        .create_index(&["vector"], IndexType::IvfHnswFlat, None, &params, true)
        .await
        .unwrap();
    let uuid_before = dataset.load_indices().await.unwrap()[0].uuid;

    // Delete after indexing so the index retains tombstones, then compact with
    // deferred remap so read-time frag_reuse remapping runs.
    dataset.delete("_rowid < 10").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    assert_eq!(
        uuid, uuid_before,
        "expected compaction to defer index remap"
    );
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let _ = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental();
    let id_metrics = LocalMetricsCollector::default();
    let id_batches = index
        .partition_reader(0, false, &id_metrics)
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let id_bytes = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental()
        .read_bytes;
    assert_eq!(id_metrics.index_cache_misses(), 0);

    dataset.index_cache.clear().await;
    let full_metrics = LocalMetricsCollector::default();
    let full_batches = index
        .partition_reader(0, true, &full_metrics)
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let full_bytes = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental()
        .read_bytes;
    assert!(
        id_bytes < full_bytes,
        "expected IVF_HNSW_FLAT row-ID-only read ({id_bytes} B) < full load ({full_bytes} B)"
    );

    let full_schema = full_batches[0].schema();
    let expected = concat_batches(&full_schema, &full_batches).unwrap();
    let actual = concat_batches(&id_batches[0].schema(), &id_batches).unwrap();
    assert_eq!(
        actual[ROW_ID].as_primitive::<UInt64Type>(),
        expected[ROW_ID].as_primitive::<UInt64Type>()
    );
}
