// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[tokio::test]
async fn test_prewarm_ivf_legacy() {
    use lance_io::assert_io_eq;

    let test_dir = TempStrDir::default();
    let test_uri = test_dir.as_str();

    let dim = DIM as i32;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
        false,
    )]));
    let vectors = generate_random_array(512 * DIM);
    let fsl = FixedSizeListArray::try_new_from_values(vectors, dim).unwrap();
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
    let batches = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

    let nlist = 4;
    let params = VectorIndexParams::with_ivf_pq_params(
        DistanceType::L2,
        IvfBuildParams::new(nlist),
        PQBuildParams::default(),
    )
    .version(IndexFileVersion::Legacy)
    .clone();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("my_idx".to_owned()),
            &params,
            true,
        )
        .await
        .unwrap();

    // Reset IO stats after index creation
    dataset.table_state.storage.as_ref().io_stats_incremental();

    // Prewarm should perform IO to load all partitions into cache
    dataset.prewarm_index("my_idx").await.unwrap();
    let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert!(
        stats.read_iops > 0,
        "prewarm should have read from disk, but read_iops was 0"
    );

    // Can query index without IO
    let q = Float32Array::from_iter_values(repeat_n(0.0, DIM));
    dataset
        .scan()
        .nearest("vector", &q, 10)
        .unwrap()
        .project(&["_rowid"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(
        stats,
        read_iops,
        0,
        "query should not perform IO after prewarm"
    );

    // Second prewarm should not need IO (already cached)
    dataset.prewarm_index("my_idx").await.unwrap();
    let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(stats, read_iops, 0, "second prewarm should not perform IO");
}

/// Count this process's descriptors for index files under `prefix`.
///
/// Deleted files still match: their `/proc` link keeps the old path with a
/// ` (deleted)` suffix.
#[cfg(target_os = "linux")]
fn count_open_index_fds(prefix: &str) -> usize {
    std::fs::read_dir("/proc/self/fd")
        .expect("read /proc/self/fd")
        .filter_map(|entry| std::fs::read_link(entry.ok()?.path()).ok())
        .filter(|target| {
            let target = target.to_string_lossy();
            target.starts_with(prefix) && target.contains("_indices")
        })
        .count()
}

/// A cached legacy index must not keep a descriptor open for the file it
/// was loaded from. Creating indexes in a loop mints a new UUID each time;
/// before the fix the session index cache pinned one descriptor per UUID,
/// which is what let descriptor counts grow with every optimize/rewrite.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn test_legacy_index_cache_does_not_pin_file_descriptors() {
    let test_dir = TempStrDir::default();
    let test_uri = test_dir.as_str();

    let dim = DIM as i32;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
        false,
    )]));
    let vectors = generate_random_array(512 * DIM);
    let fsl = FixedSizeListArray::try_new_from_values(vectors, dim).unwrap();
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
    let batches = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(batches, test_uri, None).await.unwrap();

    let params = VectorIndexParams::with_ivf_pq_params(
        DistanceType::L2,
        IvfBuildParams::new(4),
        PQBuildParams::default(),
    )
    .version(IndexFileVersion::Legacy)
    .clone();
    let query = Float32Array::from_iter_values(repeat_n(0.0, DIM));

    for round in 0..4 {
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("my_idx".to_owned()),
                &params,
                true,
            )
            .await
            .unwrap();

        // Querying opens the index, which caches it for the session.
        dataset
            .scan()
            .nearest("vector", &query, 10)
            .unwrap()
            .project(&["_rowid"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        let open_fds = count_open_index_fds(test_dir.as_str());
        assert_eq!(
            open_fds, 0,
            "round {round}: cached legacy index pinned {open_fds} descriptors"
        );
    }
}

#[tokio::test]
async fn test_prewarm_ivf_legacy_multiple_deltas() {
    use lance_io::assert_io_eq;

    let test_dir = copy_test_data_to_tmp("v0.21.0/bad_index_fragment_bitmap").unwrap();
    let test_uri = test_dir.path_str();
    let test_uri = &test_uri;

    // Trigger migration to repair legacy corrupt fragment bitmaps.
    let mut dataset = Dataset::open(test_uri).await.unwrap();
    dataset.index_statistics("vector_idx").await.unwrap();
    dataset.checkout_latest().await.unwrap();

    // Reopen dataset to avoid carrying index state in-memory from migration.
    let dataset = Dataset::open(test_uri).await.unwrap();
    let indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(indices.len(), 2, "expected two index deltas for vector_idx");
    let unique_uuids: HashSet<_> = indices.iter().map(|meta| meta.uuid).collect();
    assert_eq!(unique_uuids.len(), 2, "expected two unique index UUIDs");

    let sample_batch = dataset
        .scan()
        .limit(Some(1), None)
        .unwrap()
        .project(&["vector"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let q = sample_batch["vector"]
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .unwrap()
        .value(0)
        .as_any()
        .downcast_ref::<Float32Array>()
        .unwrap()
        .clone();

    // Reset IO stats after migration and sampling.
    dataset.table_state.storage.as_ref().io_stats_incremental();

    // Prewarm should perform IO to load all index deltas into cache.
    dataset.prewarm_index("vector_idx").await.unwrap();
    let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert!(
        stats.read_iops > 0,
        "prewarm should have read from disk, but read_iops was 0"
    );

    // Query should not perform index IO after prewarm of all deltas.
    dataset
        .scan()
        .nearest("vector", &q, 10)
        .unwrap()
        .project(&["_rowid"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(
        stats,
        read_iops,
        0,
        "query should not perform IO after prewarm"
    );

    // Second prewarm should not need IO (already cached).
    dataset.prewarm_index("vector_idx").await.unwrap();
    let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_io_eq!(stats, read_iops, 0, "second prewarm should not perform IO");
}
