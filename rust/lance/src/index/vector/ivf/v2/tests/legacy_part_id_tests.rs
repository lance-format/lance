// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

async fn append_rows(dataset: Dataset, start_id: i32, count: usize, seed: [u8; 32]) -> Dataset {
    let vectors = generate_random_array_with_seed::<Float32Type>(count * 8, seed);
    let batch = RecordBatch::try_new(
        Arc::new(dataset.schema().into()),
        vec![
            Arc::new(Int32Array::from_iter_values(
                start_id..start_id + count as i32,
            )),
            Arc::new(FixedSizeListArray::try_new_from_values(vectors, 8).unwrap()),
        ],
    )
    .unwrap();
    InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap()
}

async fn vector_segments(dataset: &Dataset) -> usize {
    dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .filter(|idx| idx.name == "vector_idx")
        .count()
}

async fn assert_recall(dataset: &Dataset, filter: Option<&str>, min_recall: f32, nprobes: usize) {
    let mut scan = dataset.scan();
    scan.project(&["i", "vector"]).unwrap();
    if let Some(predicate) = filter {
        scan.filter(predicate).unwrap();
    }
    let rows = scan.try_into_batch().await.unwrap();
    let (ids, vecs) = (
        rows["i"].as_primitive::<Int32Type>(),
        rows["vector"].as_fixed_size_list(),
    );

    let (mut hits, mut total, mut self_hits, mut queries) = (0, 0, 0, 0);
    for row in (0..rows.num_rows()).step_by((rows.num_rows() / 16).max(1)) {
        let query = vecs.value(row);
        let run = |use_index: bool| {
            let (dataset, query) = (dataset.clone(), query.clone());
            async move {
                let mut s = dataset.scan();
                s.project(&["i"])
                    .unwrap()
                    .nearest("vector", query.as_ref(), 10)
                    .unwrap()
                    .minimum_nprobes(nprobes)
                    .use_index(use_index);
                if let Some(predicate) = filter {
                    s.filter(predicate).unwrap().prefilter(true);
                }
                let plan = s.explain_plan(false).await.unwrap();
                let found = s.try_into_batch().await.unwrap()["i"]
                    .as_primitive::<Int32Type>()
                    .values()
                    .to_vec();
                (plan, found)
            }
        };
        let (plan, got) = run(true).await;
        assert!(plan.contains("ANNSubIndex: name=vector_idx,"), "{plan}");
        assert_eq!(got.iter().copied().collect::<HashSet<_>>().len(), got.len());
        let (_, exact) = run(false).await;
        hits += got.iter().filter(|id| exact.contains(id)).count();
        total += exact.len();
        self_hits += usize::from(got.contains(&ids.value(row)));
        queries += 1;
    }
    let recall = hits as f32 / total as f32;
    assert!(recall >= min_recall, "recall {recall} < {min_recall}");
    assert!(self_hits * 10 >= queries * 9, "self {self_hits}/{queries}");
}

/// Real pre-0.21 (`v0.18.2/ivf_hnsw_sq`) and single-partition 0.23-0.25
/// (`v0.24.1/ivf_flat_single_partition`) fixtures whose `auxiliary.idx` keeps
/// `__ivf_part_id` must support search, stats, append+merge, compaction, and
/// optimize(0)+merge with brute-force-verified recall.
#[rstest]
#[case::v0_18_2_ivf_hnsw_sq("v0.18.2/ivf_hnsw_sq", 256, 2, 0.8, true)]
#[case::v0_24_1_ivf_flat("v0.24.1/ivf_flat_single_partition", 128, 1, 1.0, false)]
#[tokio::test]
async fn test_legacy_part_id_index_search_optimize_and_compact(
    #[case] fixture: &str,
    #[case] initial_rows: i32,
    #[case] nprobes: usize,
    #[case] min_recall: f32,
    #[case] defer_index_remap: bool,
) {
    // 1. Search (unfiltered + filtered), stats, and direct append+merge.
    let dir = copy_test_data_to_tmp(fixture).unwrap();
    let ds = Dataset::open(&dir.path_str()).await.unwrap();
    Box::pin(assert_recall(&ds, None, min_recall, nprobes)).await;
    Box::pin(assert_recall(&ds, Some("i % 2 = 0"), min_recall, nprobes)).await;
    let stats: serde_json::Value =
        serde_json::from_str(&ds.index_statistics("vector_idx").await.unwrap()).unwrap();
    assert_eq!(stats["num_indices"], 1);
    let mut ds = Box::pin(append_rows(ds, initial_rows, 32, [7; 32])).await;
    Box::pin(ds.optimize_indices(&OptimizeOptions::merge(1)))
        .await
        .unwrap();
    assert_eq!(vector_segments(&ds).await, 1);
    Box::pin(assert_recall(&ds, None, min_recall, nprobes)).await;
    Box::pin(assert_recall(&ds, Some("i % 2 = 0"), min_recall, nprobes)).await;

    // 2. Delete + compaction, then append + optimize(0) new segment -> merge(2).
    let dir = copy_test_data_to_tmp(fixture).unwrap();
    let mut ds = Dataset::open(&dir.path_str()).await.unwrap();
    ds.delete("i < 20").await.unwrap();
    Box::pin(compact_files(
        &mut ds,
        CompactionOptions {
            defer_index_remap,
            ..Default::default()
        },
        None,
    ))
    .await
    .unwrap();
    Box::pin(assert_recall(&ds, None, min_recall, nprobes)).await;
    let mut ds = Box::pin(append_rows(ds, initial_rows, 32, [9; 32])).await;
    Box::pin(ds.optimize_indices(&OptimizeOptions::append()))
        .await
        .unwrap();
    assert_eq!(vector_segments(&ds).await, 2);
    Box::pin(assert_recall(&ds, None, min_recall, nprobes)).await;
    // Both segments of a partition are read with the same columns.
    for partition_id in 0..nprobes {
        let stream = Box::pin(ds.read_index_partition("vector_idx", partition_id, true))
            .await
            .unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        assert!(batches.iter().all(|batch| batch.num_columns() == 2));
    }
    Box::pin(ds.optimize_indices(&OptimizeOptions::merge(2)))
        .await
        .unwrap();
    assert_eq!(vector_segments(&ds).await, 1);
    Box::pin(assert_recall(&ds, None, min_recall, nprobes)).await;
}
