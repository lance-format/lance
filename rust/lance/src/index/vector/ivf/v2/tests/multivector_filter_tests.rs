// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Prefiltered searches of multivector rows through an IVF_HNSW index.

use super::*;
use datafusion::config::ConfigOptions;
use datafusion::physical_optimizer::{PhysicalOptimizerRule, sanity_checker::SanityCheckPlan};
use lance_datafusion::utils::PARTITIONS_SEARCHED_METRIC;

/// A unit vector of `dim` dimensions whose cosine with the axis `axis` is
/// `cos`; the rest of its length lies along the axis `other`.
fn unit_vector(dim: usize, axis: usize, cos: f32, other: usize) -> Vec<f32> {
    let mut vector = vec![0.0_f32; dim];
    vector[axis] = cos;
    vector[other] = (1.0 - cos * cos).sqrt();
    vector
}

fn fixed_size_list(vectors: impl IntoIterator<Item = Vec<f32>>, dim: usize) -> FixedSizeListArray {
    let values = Float32Array::from_iter_values(vectors.into_iter().flatten());
    FixedSizeListArray::try_new_from_values(values, dim as i32).unwrap()
}

/// Writes `rows` as multivectors with ids `0..` and indexes them with a cosine
/// IVF_HNSW index, scalar quantized when `quantized`, whose partitions have the
/// given `centroids`.
async fn index_multivectors(
    dir: &TempStrDir,
    rows: Vec<Vec<Vec<f32>>>,
    centroids: Vec<Vec<f32>>,
    quantized: bool,
) -> Dataset {
    let dim = centroids[0].len();
    let num_rows = rows.len() as u64;
    let offsets = OffsetBuffer::from_lengths(rows.iter().map(Vec::len));
    let values = fixed_size_list(rows.into_iter().flatten(), dim);
    let item = Arc::new(Field::new("item", values.data_type().clone(), true));
    let vectors: ArrayRef = Arc::new(ListArray::new(item, offsets, Arc::new(values), None));
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(UInt64Array::from_iter_values(0..num_rows)) as ArrayRef,
        ),
        ("vector", vectors),
    ])
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();

    let num_partitions = centroids.len();
    let centroids = fixed_size_list(centroids, dim);
    let ivf = IvfBuildParams::try_with_centroids(num_partitions, Arc::new(centroids)).unwrap();
    let hnsw = HnswBuildParams::default();
    let params = if quantized {
        VectorIndexParams::with_ivf_hnsw_sq_params(
            DistanceType::Cosine,
            ivf,
            hnsw,
            SQBuildParams::default(),
        )
    } else {
        VectorIndexParams::ivf_hnsw(DistanceType::Cosine, ivf, hnsw)
    };
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    dataset
}

/// A prefiltered search for 5 rows that probes `nprobes` partitions first.
struct FilteredSearch<'a> {
    query: Vec<Vec<f32>>,
    filter: &'a str,
    nprobes: usize,
    refine_factor: Option<u32>,
    upper_bound: Option<f32>,
}

impl FilteredSearch<'_> {
    /// The ids and distances of the rows it returns.
    async fn run(&self, dataset: &Dataset, use_index: bool) -> Vec<(u64, f32)> {
        let dim = self.query[0].len();
        let query = fixed_size_list(self.query.clone(), dim);
        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", &query, 5)
            .unwrap()
            .distance_metric(DistanceType::Cosine)
            .use_index(use_index)
            .minimum_nprobes(self.nprobes)
            .search_effort(0.0)
            .unwrap()
            .prefilter(true)
            .filter(self.filter)
            .unwrap();
        if let Some(factor) = self.refine_factor {
            scanner.refine(factor);
        }
        if self.upper_bound.is_some() {
            scanner.distance_range(None, self.upper_bound);
        }
        let results = scanner.try_into_batch().await.unwrap();
        results["id"]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .zip(
                results[DIST_COL]
                    .as_primitive::<Float32Type>()
                    .values()
                    .iter()
                    .copied(),
            )
            .collect()
    }

    /// Checks that the index returns the rows of the flat search, in its order
    /// and with its distances up to the error of a quantized index, and that
    /// the flat search returns `expected_rows` rows.
    async fn assert_matches_flat(&self, dataset: &Dataset, expected_rows: usize) {
        let expected = self.run(dataset, false).await;
        assert_eq!(expected.len(), expected_rows, "{expected:?}");
        let actual = self.run(dataset, true).await;
        let ids = |hits: &[(u64, f32)]| hits.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        assert_eq!(ids(&actual), ids(&expected), "{actual:?} vs {expected:?}");
        for ((id, distance), (_, exact)) in actual.iter().zip(&expected) {
            assert!(
                (distance - exact).abs() < 0.02,
                "row {id}: {distance} vs {exact}"
            );
        }
    }
}

/// A filter that matches at most `k` multivector rows returns all of them, with
/// the distances a flat search computes, even when the first partitions probed
/// for a query vector do not hold a vector of every matching row.
#[rstest]
#[tokio::test]
async fn test_multivector_xtr_scores_rows_of_a_selective_filter(
    #[values(false, true)] quantized: bool,
    #[values(1, 2)] num_query_vectors: usize,
    #[values(None, Some(1), Some(2))] refine_factor: Option<u32>,
    #[values(false, true)] bounded: bool,
) {
    const DIM: usize = 16;
    // A vector in the partition of `axis`, with cosine `cos` to that axis.
    let near_axis = |axis: usize, cos: f32| unit_vector(DIM, axis, cos, axis + 8);
    let mut near_axis_2 = vec![0.0_f32; DIM];
    near_axis_2[0] = 0.1;
    near_axis_2[2] = 0.99_f32.sqrt();

    // Only rows 0 to 3 pass the filter. The first has more than `k` vectors in
    // the partition nearest to the first query vector.
    let mut rows = vec![
        (0..6)
            .map(|i| near_axis(0, 0.95 - 0.01 * i as f32))
            .chain([near_axis(1, 0.9)])
            .collect::<Vec<_>>(),
        vec![near_axis(0, 0.8), near_axis(2, 0.9)],
        vec![near_axis(1, 0.7), near_axis(3, 0.9)],
        vec![near_axis_2, near_axis(3, 0.8)],
    ];
    rows.extend((4..64).map(|row| {
        let cos = 0.6 + 0.005 * row as f32;
        vec![near_axis(row % 4, cos), near_axis((row + 1) % 4, cos)]
    }));
    let centroids = (0..4).map(|axis| near_axis(axis, 1.0)).collect();
    let test_dir = TempStrDir::default();
    let dataset = index_multivectors(&test_dir, rows, centroids, quantized).await;

    let search = FilteredSearch {
        query: (0..num_query_vectors)
            .map(|axis| near_axis(axis, 1.0))
            .collect(),
        filter: "id < 4",
        nprobes: 1,
        refine_factor,
        upper_bound: bounded.then_some(if num_query_vectors == 1 { 0.95 } else { 1.5 }),
    };
    search
        .assert_matches_flat(&dataset, if bounded { 3 } else { 4 })
        .await;
}

/// The scoring reads the candidates of a query vector closest first and stops at
/// its limit, so they must arrive in that order when parts of the plan run in
/// parallel.
#[rstest]
#[tokio::test]
async fn test_multivector_xtr_scores_the_closest_candidates(
    #[values(false, true)] quantized: bool,
) {
    // The lower its id, the closer a row is to the query vector. All 200 rows are
    // candidates, and the scoring reads 50 of them.
    const DIM: usize = 16;
    let rows = (0..200)
        .map(|row| {
            let cos = match row {
                0..5 => 0.95 - 0.05 * row as f32,
                _ => 0.6 - 0.002 * row as f32,
            };
            vec![unit_vector(DIM, row % 4, cos, 8 + row % 4)]
        })
        .collect();
    let centroids = (0..4)
        .map(|axis| unit_vector(DIM, axis, 1.0, 8 + axis))
        .collect();
    let test_dir = TempStrDir::default();
    let dataset = index_multivectors(&test_dir, rows, centroids, quantized).await;

    let mut query = vec![0.0_f32; DIM];
    query[..4].fill(0.5);
    let mut scanner = dataset.scan();
    scanner
        .nearest("vector", &Float32Array::from(query), 5)
        .unwrap()
        .distance_metric(DistanceType::Cosine)
        .nprobes(4)
        .batch_size(8)
        .target_parallelism(4);

    let plan = scanner.create_plan().await.unwrap();
    SanityCheckPlan::new()
        .optimize(plan, &ConfigOptions::default())
        .unwrap();
    let results = scanner.try_into_batch().await.unwrap();
    assert_eq!(
        results["id"].as_primitive::<UInt64Type>().values(),
        &[0, 1, 2, 3, 4]
    );
}

/// A query with many vectors runs within a small spilling memory pool, as
/// callers that execute the scanner's plan with spilling enabled do. The
/// candidates of each query vector are limited by row without a full sort, so
/// the query vectors do not each reserve a sort's merge memory.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_multivector_xtr_many_query_vectors_in_a_small_spilling_pool() {
    use futures::TryStreamExt;
    use lance_datafusion::exec::{LanceExecutionOptions, execute_plan};

    const DIM: usize = 16;
    let rows = (0..200)
        .map(|row| {
            let cos = 0.6 + 0.001 * row as f32;
            vec![
                unit_vector(DIM, row % 4, cos, 8 + row % 4),
                unit_vector(DIM, (row + 1) % 4, cos, 8 + (row + 1) % 4),
            ]
        })
        .collect();
    let centroids = (0..4)
        .map(|axis| unit_vector(DIM, axis, 1.0, 8 + axis))
        .collect();
    let test_dir = TempStrDir::default();
    drop(index_multivectors(&test_dir, rows, centroids, false).await);

    let query = fixed_size_list(
        (0..32).map(|i| unit_vector(DIM, i % 4, 0.9, 8 + (i + 1) % 4)),
        DIM,
    );
    // Opened for each search, so that the index is read from storage and the
    // partitions of the query vectors arrive in several batches at once.
    let scanner = async || {
        let dataset = crate::Dataset::open(test_dir.as_str()).await.unwrap();
        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", &query, 5)
            .unwrap()
            .distance_metric(DistanceType::Cosine)
            .nprobes(4);
        scanner
    };
    let expected = scanner().await.try_into_batch().await.unwrap();
    assert_eq!(expected.num_rows(), 5);

    // Repeated, because how many query vectors hold memory at the same time
    // depends on when their partitions arrive.
    for _ in 0..10 {
        let plan = scanner().await.create_plan().await.unwrap();
        let options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(64 * 1024 * 1024),
            ..Default::default()
        };
        let batches = execute_plan(plan, options)
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let actual = arrow::compute::concat_batches(&expected.schema(), &batches).unwrap();
        assert_eq!(
            actual.column_by_name("id").unwrap().to_data(),
            expected.column_by_name("id").unwrap().to_data()
        );
        assert_eq!(
            actual.column_by_name(DIST_COL).unwrap().to_data(),
            expected.column_by_name(DIST_COL).unwrap().to_data()
        );
    }
}

/// A matching row is not crowded out of the candidates of a query vector by
/// another matching row with more vectors near that query vector than the
/// query vector keeps candidates (`k` times `LANCE_XTR_OVERFETCH`, 50 by
/// default).
#[rstest]
#[tokio::test]
async fn test_multivector_xtr_keeps_rows_behind_a_spread_row(
    #[values(false, true)] quantized: bool,
    #[values(50, 64)] nprobes: usize,
) {
    // 64 partitions, one per axis 0 to 63. The query vector leans towards the
    // axes 0 to 62, so the partition of the axis 63 is probed last.
    const DIM: usize = 128;
    let mut query = vec![0.0_f32; DIM];
    query[..63].fill(0.1);
    query[127] = 1.0;

    // Only rows 0 and 1 pass the filter. Row 0 has a vector in each of the
    // partitions 0 to 62, each nearer to the query vector than the one vector
    // of row 1, in the partition 63.
    let mut rows = vec![
        (0..63)
            .map(|axis| unit_vector(DIM, axis, 0.8, 127))
            .collect::<Vec<_>>(),
        vec![unit_vector(DIM, 63, 0.8, 64)],
    ];
    rows.extend((2..66).map(|row| vec![unit_vector(DIM, row - 2, 0.7, 126)]));
    let centroids = (0..64)
        .map(|axis| unit_vector(DIM, axis, 1.0, 127))
        .collect();
    let test_dir = TempStrDir::default();
    let dataset = index_multivectors(&test_dir, rows, centroids, quantized).await;

    // With 50 probes the search scores row 1 without probing its partition;
    // with 64 it finds row 1 there.
    let search = FilteredSearch {
        query: vec![query],
        filter: "id < 2",
        nprobes,
        refine_factor: None,
        upper_bound: None,
    };
    search.assert_matches_flat(&dataset, 2).await;
}

/// A filter raises the first probes of a query vector by the fraction of rows
/// that it passes, however many vectors a row has.
#[tokio::test]
async fn test_multivector_xtr_filter_budget_counts_rows() {
    // 128 partitions, one per axis 0 to 127, all equally far from the query
    // vector. Each of the 128 rows has vectors in eight of them.
    const DIM: usize = 256;
    let rows = (0..128)
        .map(|row| {
            (0..8)
                .map(|i| unit_vector(DIM, (row + 16 * i) % 128, 0.8, 128 + row))
                .collect::<Vec<_>>()
        })
        .collect();
    let centroids = (0..128)
        .map(|axis| unit_vector(DIM, axis, 1.0, 255))
        .collect();
    let test_dir = TempStrDir::default();
    let dataset = index_multivectors(&test_dir, rows, centroids, false).await;
    let mut query = vec![0.0_f32; DIM];
    query[..128].fill(1.0);
    let query = Float32Array::from(query);

    let partitions_searched = async |filter: Option<&str>| {
        let partitions = Arc::new(AtomicUsize::new(0));
        let counter = partitions.clone();
        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", &query, 5)
            .unwrap()
            .distance_metric(DistanceType::Cosine)
            .prefilter(true)
            .scan_stats_callback(Arc::new(move |stats| {
                let searched = stats.all_counts[PARTITIONS_SEARCHED_METRIC];
                counter.store(searched, Ordering::Relaxed);
            }));
        if let Some(filter) = filter {
            scanner.filter(filter).unwrap();
        }
        assert_eq!(scanner.try_into_batch().await.unwrap().num_rows(), 5);
        partitions.load(Ordering::Relaxed)
    };
    let unfiltered = partitions_searched(None).await;
    assert_eq!(partitions_searched(Some("id > 0")).await, unfiltered);
    // An eighth of the rows pass, so k = 5 gets the budget of k = 40.
    let selective = partitions_searched(Some("id < 16")).await;
    assert!(
        unfiltered < selective && selective < 128,
        "{unfiltered} partitions without a filter, {selective} with it"
    );
}
