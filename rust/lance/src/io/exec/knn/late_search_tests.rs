// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Late search across the segments of an index: a segment stops only when nearer
//! partitions, of whichever segment, hold enough rows.

use std::sync::Arc;

use arrow::datatypes::Int32Type;
use arrow_array::cast::AsArray;
use arrow_array::{
    Array, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
    UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lance_arrow::FixedSizeListArrayExt;
use lance_index::IndexType;
use lance_index::vector::bq::RQBuildParams;
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_linalg::distance::DistanceType;
use rstest::rstest;

use super::found_rows::ProbePosition;
use super::tests::{base_query, empty_prefilter, prepared_index_multi, prepared_metrics};
use super::{ANNIvfEarlySearchResults, ANNIvfSubIndexExec, KNN_INDEX_SCHEMA};
use crate::Dataset;
use crate::index::vector::VectorIndexParams;
use crate::index::{CreateIndexBuilder, DatasetIndexExt};

/// Centroid distances of the four partitions of a segment, with one row in each.
const CENTROID_DISTANCES: [f32; 4] = [0.1, 0.2, 0.3, 0.4];

/// Run the late search of this segment after its first partition was searched, and
/// return the partitions it searches.
async fn late_search(state: Arc<ANNIvfEarlySearchResults>, query_parallelism: i32) -> Vec<usize> {
    let (index, _, searched_partitions, _) =
        prepared_index_multi(vec![vec![20], vec![21], vec![22], vec![23]]);
    let mut query = base_query();
    query.k = state.k;
    query.minimum_nprobes = 1;
    query.maximum_nprobes = None;
    query.query_parallelism = query_parallelism;
    let prefilter = empty_prefilter().await;
    ANNIvfSubIndexExec::late_search(
        index,
        query,
        Arc::new(UInt32Array::from(vec![0, 1, 2, 3])),
        Arc::new(Float32Array::from(CENTROID_DISTANCES.to_vec())),
        prefilter.clone(),
        prefilter,
        prepared_metrics(),
        state,
        None,
        None,
        None,
        None,
    )
    .try_collect::<Vec<_>>()
    .await
    .unwrap();
    searched_partitions.lock().unwrap().clone()
}

/// Another segment found `k` rows, in a partition at this distance and rank.
#[rstest]
#[case::nearer(0.15, 0, vec![])]
#[case::between_two_partitions(0.25, 0, vec![1])]
#[case::same_partition(0.3, 2, vec![1, 2])]
#[tokio::test]
async fn test_late_search_counts_rows_of_nearer_partitions(
    #[case] centroid_distance: f32,
    #[case] rank: usize,
    #[case] expected_partitions: Vec<usize>,
    #[values(false, true)] is_late: bool,
    #[values(1, 2)] query_parallelism: i32,
) {
    let state = Arc::new(ANNIvfEarlySearchResults::new(1, 3));
    let found = RecordBatch::try_new(
        KNN_INDEX_SCHEMA.clone(),
        vec![
            Arc::new(Float32Array::from(vec![5.0, 6.0, 7.0])),
            Arc::new(UInt64Array::from(vec![90, 91, 92])),
        ],
    )
    .unwrap();
    let mut distances = vec![0.0; rank];
    distances.push(centroid_distance);
    let position = ProbePosition::new(&Float32Array::from(distances), rank);
    if is_late {
        state.record_late_batch(&found, None, position);
    } else {
        state.record_initial_batch(&found, position);
    }
    assert_eq!(
        late_search(state, query_parallelism).await,
        expected_partitions
    );
}

/// The other segments see how far this one had to go for its rows.
#[rstest]
#[tokio::test]
async fn test_late_search_records_rows_at_their_partition(#[values(1, 2)] query_parallelism: i32) {
    let state = Arc::new(ANNIvfEarlySearchResults::new(1, 2));
    late_search(state.clone(), query_parallelism).await;
    // Partitions 1 and 2 hold the two nearest rows.
    let distances = Float32Array::from(CENTROID_DISTANCES.to_vec());
    let found = state.found.lock().unwrap();
    assert!(!found.has_k_before(ProbePosition::new(&distances, 2)));
    assert!(found.has_k_before(ProbePosition::new(&distances, 3)));
}

const ROWS_PER_CLUSTER: usize = 8;
const DIM: usize = 8;

/// Vectors on a line, at these places.
fn vectors(xs: impl IntoIterator<Item = f32>) -> FixedSizeListArray {
    let values = xs.into_iter().flat_map(|x| {
        let mut vector = [0.0; DIM];
        vector[0] = x;
        vector
    });
    FixedSizeListArray::try_new_from_values(Float32Array::from_iter_values(values), DIM as i32)
        .unwrap()
}

type IndexParams = fn(IvfBuildParams) -> VectorIndexParams;

fn ivf_flat(ivf: IvfBuildParams) -> VectorIndexParams {
    VectorIndexParams::with_ivf_flat_params(DistanceType::L2, ivf)
}

fn ivf_hnsw(ivf: IvfBuildParams) -> VectorIndexParams {
    VectorIndexParams::ivf_hnsw(DistanceType::L2, ivf, HnswBuildParams::default())
}

fn ivf_rq(ivf: IvfBuildParams) -> VectorIndexParams {
    VectorIndexParams::with_ivf_rq_params(DistanceType::L2, ivf, RQBuildParams::new(1))
}

/// A dataset with one index segment per entry. A segment has a partition at each
/// `(x, label)`, with rows of this label at `x + offset` and a little beyond.
async fn write_segments(segments: &[(f32, Vec<(f32, i32)>)], index_params: IndexParams) -> Dataset {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("label", DataType::Int32, false),
        Field::new("vec", vectors([0.0]).data_type().clone(), true),
    ]));
    let mut dataset: Option<Dataset> = None;
    let mut next_id = 0;
    for (offset, clusters) in segments {
        let rows: Vec<(f32, i32)> = clusters
            .iter()
            .flat_map(|&(x, label)| {
                (0..ROWS_PER_CLUSTER).map(move |i| (x + offset + i as f32 * 0.01, label))
            })
            .collect();
        let ids = next_id..next_id + rows.len() as i32;
        next_id = ids.end;
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(ids)),
                Arc::new(Int32Array::from_iter_values(
                    rows.iter().map(|&(_, label)| label),
                )),
                Arc::new(vectors(rows.iter().map(|&(x, _)| x))),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new([Ok(batch)], schema.clone());
        match &mut dataset {
            Some(dataset) => dataset.append(reader, None).await.unwrap(),
            None => dataset = Some(Dataset::write(reader, "memory://", None).await.unwrap()),
        }
    }
    let mut dataset = dataset.unwrap();
    let mut built = Vec::with_capacity(segments.len());
    for (fragment, (_, clusters)) in segments.iter().enumerate() {
        let centroids = Arc::new(vectors(clusters.iter().map(|&(x, _)| x)));
        let ivf = IvfBuildParams::try_with_centroids(clusters.len(), centroids).unwrap();
        let params = index_params(ivf);
        built.push(
            CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params)
                .name("vec_idx".into())
                .fragments(vec![fragment as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("vec_idx", "vec", built)
        .await
        .unwrap();
    dataset
}

/// The ids of the `k` nearest rows with label 1 for each query.
async fn nearest_ids(
    dataset: &Dataset,
    queries: &dyn Array,
    k: usize,
    minimum_nprobes: usize,
    use_index: bool,
) -> Vec<Vec<i32>> {
    let mut scanner = dataset.scan();
    scanner
        .nearest("vec", queries, k)
        .unwrap()
        .use_index(use_index)
        // Begin with this many partitions per segment, whatever the filter passes.
        .minimum_nprobes(minimum_nprobes)
        .search_effort(0.0)
        .unwrap()
        .prefilter(true)
        .filter("label = 1")
        .unwrap()
        .project(&["id"])
        .unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<Int32Type>().values();
    let Some(query_index) = batch.column_by_name("query_index") else {
        return vec![ids.to_vec()];
    };
    let query_index = query_index.as_primitive::<Int32Type>().values();
    let mut per_query = vec![vec![]; queries.len()];
    for (&id, &query) in ids.iter().zip(query_index) {
        per_query[query as usize].push(id);
    }
    per_query
}

/// With a filter on rows away from the query, every segment has to probe on until
/// it reaches them, and the segments do not reach them at the same time.
#[rstest]
// The second segment has one partition, so its first probe finds k rows. The
// nearest rows are in the second partition of the first segment.
#[case::first_probe_finds_far_rows(
    vec![(0.0, vec![(0.0, 0), (10.0, 1), (20.0, 0), (30.0, 0)]), (0.0, vec![(50.0, 1)])],
    1,
)]
// The same with two initial probes, of which the second finds the far rows.
#[case::last_initial_probe_finds_far_rows(
    vec![(0.0, vec![(0.0, 0), (10.0, 0), (20.0, 1), (30.0, 0)]), (0.0, vec![(0.0, 0), (50.0, 1)])],
    2,
)]
// The first late probe of the second segment finds k rows, but those behind the
// second late probe of the first segment are nearer.
#[case::first_late_probe_finds_far_rows(
    vec![(0.0, vec![(0.0, 0), (10.0, 0), (20.0, 1), (30.0, 0)]), (0.0, vec![(1.0, 0), (50.0, 1)])],
    1,
)]
// Both segments have the same centroids, like after an append. Each holds k rows
// of the same cluster, and the nearest ones alternate between them.
#[case::same_centroids(
    vec![(0.0, vec![(0.0, 0), (10.0, 0), (20.0, 1)]), (0.005, vec![(0.0, 0), (10.0, 0), (20.0, 1)])],
    1,
)]
#[tokio::test]
async fn test_filtered_search_finds_the_nearest_rows_of_all_segments(
    #[case] segments: Vec<(f32, Vec<(f32, i32)>)>,
    #[case] minimum_nprobes: usize,
    #[values(ivf_flat, ivf_hnsw)] index_params: IndexParams,
) {
    let dataset = write_segments(&segments, index_params).await;
    let k = 4;
    let query = vectors([0.0]).value(0);
    let expected = nearest_ids(&dataset, &query, k, minimum_nprobes, false).await;
    assert_eq!(expected[0].len(), k);
    assert_eq!(
        nearest_ids(&dataset, &query, k, minimum_nprobes, true).await,
        expected
    );

    let batch = vectors([0.0, 0.5]);
    let expected = nearest_ids(&dataset, &batch, k, minimum_nprobes, false).await;
    assert_eq!(expected.len(), 2);
    assert_eq!(
        nearest_ids(&dataset, &batch, k, minimum_nprobes, true).await,
        expected
    );
}

/// IVF_RQ waits for the initial search of all segments before it decides how to go
/// on. The far rows of one segment must not end the search there either.
#[tokio::test]
async fn test_filtered_rabitq_search_goes_on_after_far_rows() {
    let labeled = 30;
    let clusters = (0..40).map(|i| (i as f32 * 10.0, i32::from(i == labeled)));
    let segments = [
        (0.0, clusters.collect::<Vec<_>>()),
        (0.0, vec![(1000.0, 1)]),
    ];
    let dataset = write_segments(&segments, ivf_rq).await;
    let query = vectors([0.0]).value(0);
    // With its first partitions in memory, the search does not read the rows of the
    // filter directly instead.
    let mut warm_up = dataset.scan();
    warm_up
        .nearest("vec", &query, 4)
        .unwrap()
        .minimum_nprobes(25);
    warm_up.try_into_batch().await.unwrap();

    let mut scanner = dataset.scan();
    scanner
        .nearest("vec", &query, 4)
        .unwrap()
        .prefilter(true)
        .filter("label = 1")
        .unwrap()
        .project(&["id"])
        .unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<Int32Type>().values();
    let nearest_cluster =
        labeled * ROWS_PER_CLUSTER as i32..(labeled + 1) * ROWS_PER_CLUSTER as i32;
    assert_eq!(ids.len(), 4);
    assert!(
        ids.iter().all(|id| nearest_cluster.contains(id)),
        "{ids:?} must be rows of the nearest cluster {nearest_cluster:?}"
    );
}
