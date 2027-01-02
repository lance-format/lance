// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Late search across the segments of an index: a segment stops only when nearer
//! partitions, of whichever segment, hold enough rows.

use std::ops::Range;
use std::sync::{Arc, Mutex};

use arrow::datatypes::Int32Type;
use arrow_array::cast::AsArray;
use arrow_array::{
    Array, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
    UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use futures::TryStreamExt;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::prefilter::PreFilter;
use lance_index::vector::Query;
use lance_index::vector::bq::RQBuildParams;
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_io::read_budget::{QueryId, ReadMemoryBudget};
use lance_linalg::distance::DistanceType;
use lance_select::RowAddrMask;
use rstest::rstest;

use super::found_rows::ProbePosition;
use super::match_spread::count_matches;
use super::tests::{
    base_query, empty_prefilter, prefilter_with_mask, prepared_index_multi, prepared_metrics,
};
use super::{
    ANNIvfEarlySearchResults, ANNIvfSubIndexExec, AnnIndexMetrics, KNN_INDEX_SCHEMA,
    measures_spread,
};
use crate::dataset::WriteParams;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::vector::VectorIndexParams;
use crate::index::vector::ivf::search_memory::{PartitionSearchMemory, SegmentSearchMemory};
use crate::index::{CreateIndexBuilder, DatasetIndexExt};
use crate::session::Session;
use crate::{Dataset, Result};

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

/// A segment of 40 partitions with 10 rows each, of which some pass the filter,
/// searches the partitions that an unfiltered search for as many neighbors as there
/// are rows up to the 4th match would.
#[rstest]
// 4 neighbors: 6 partitions.
#[case::every_row_passes(3, 4, |_| true, 3..6)]
// The 4th match is in the 4th partition, so up to 40 neighbors: 9 partitions.
#[case::one_row_per_partition_passes(3, 3, |id| id % 10 == 0, 3..9)]
// The first matches are in the 11th partition, 104 neighbors: 12 partitions.
#[case::only_farther_rows_pass(3, 0, |id| id >= 100, 3..12)]
// The matches are near, but an approximate search returned only two of them.
#[case::search_returned_too_few(8, 2, |_| true, 8..9)]
#[tokio::test]
async fn test_late_search_goes_as_far_as_the_matches_are_spread(
    #[case] initial_nprobes: usize,
    #[case] num_found: usize,
    #[case] passes: fn(u64) -> bool,
    #[case] expected_partitions: Range<usize>,
) {
    let row_ids: Vec<Vec<u64>> = (0..40)
        .map(|id| (id * 10..id * 10 + 10).collect())
        .collect();
    let matches: Vec<u64> = (0..400).filter(|&id| passes(id)).collect();
    let mask = RowAddrMask::from_allowed(matches.iter().collect());
    let prefilter = prefilter_with_mask(Some(mask)).await;
    let (index, _, searched_partitions, _) = prepared_index_multi(row_ids);
    let mut query = base_query();
    query.k = 4;
    query.minimum_nprobes = initial_nprobes;
    query.maximum_nprobes = None;
    query.query_parallelism = 1;
    let distances = Arc::new(Float32Array::from_iter_values((0..40).map(|i| i as f32)));
    let state = Arc::new(ANNIvfEarlySearchResults::new(1, 4).with_measured_spread());
    let found = RecordBatch::try_new(
        KNN_INDEX_SCHEMA.clone(),
        vec![
            Arc::new(Float32Array::from(vec![0.0; num_found])),
            Arc::new(UInt64Array::from(matches[..num_found].to_vec())),
        ],
    )
    .unwrap();
    state.record_initial_batch(&found, ProbePosition::farthest(&distances, initial_nprobes));
    prefilter.wait_for_ready().await.unwrap();
    ANNIvfSubIndexExec::late_search(
        index,
        query,
        Arc::new(UInt32Array::from_iter_values(0..40)),
        distances,
        prefilter.clone(),
        prefilter.clone(),
        prepared_metrics(),
        state,
        None,
        // The mock index returns every row, so leave out the others here.
        Some(prefilter.mask()),
        None,
        None,
    )
    .try_collect::<Vec<_>>()
    .await
    .unwrap();
    assert_eq!(
        *searched_partitions.lock().unwrap(),
        expected_partitions.collect::<Vec<_>>()
    );
}

/// Prefilter that only knows what it is made of.
struct FilterKind {
    is_empty: bool,
    deletions_only: bool,
}

#[async_trait]
impl PreFilter for FilterKind {
    async fn wait_for_ready(&self) -> Result<()> {
        Ok(())
    }

    fn is_empty(&self) -> bool {
        self.is_empty
    }

    fn deletions_only(&self) -> bool {
        self.deletions_only
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        Arc::new(RowAddrMask::all_rows())
    }

    fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        self.mask().selected_indices(row_ids)
    }
}

#[rstest]
#[case::filter(false, false, |_: &mut Query| (), true)]
#[case::no_filter(true, false, |_: &mut Query| (), false)]
// Deleted rows say nothing about where the others are.
#[case::deletions_only(false, true, |_: &mut Query| (), false)]
// The search does not report matches out of the range.
#[case::lower_bound(false, false, |query: &mut Query| query.lower_bound = Some(1.0), false)]
#[case::upper_bound(false, false, |query: &mut Query| query.upper_bound = Some(1.0), false)]
#[case::fixed_nprobes(false, false, |query: &mut Query| query.maximum_nprobes = Some(1), false)]
#[case::large_k(false, false, |query: &mut Query| query.k = 10_001, false)]
fn test_measures_the_spread_of_filtered_rows(
    #[case] is_empty: bool,
    #[case] deletions_only: bool,
    #[case] change: fn(&mut Query),
    #[case] expected: bool,
) {
    let mut query = base_query();
    query.minimum_nprobes = 1;
    query.maximum_nprobes = None;
    change(&mut query);
    let prefilter = FilterKind {
        is_empty,
        deletions_only,
    };
    assert_eq!(measures_spread(&query, &prefilter), expected);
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

fn ivf_pq(ivf: IvfBuildParams) -> VectorIndexParams {
    VectorIndexParams::with_ivf_pq_params(DistanceType::L2, ivf, PQBuildParams::new(2, 4))
}

fn ivf_rq(ivf: IvfBuildParams) -> VectorIndexParams {
    VectorIndexParams::with_ivf_rq_params(DistanceType::L2, ivf, RQBuildParams::new(1))
}

/// A dataset with one index segment per entry. A segment has a partition at each
/// `(x, label)`, with rows of this label at `x + offset` and a little beyond.
async fn write_segments(segments: &[(f32, Vec<(f32, i32)>)], index_params: IndexParams) -> Dataset {
    write_segments_in(Arc::default(), segments, index_params).await
}

async fn write_segments_in(
    session: Arc<Session>,
    segments: &[(f32, Vec<(f32, i32)>)],
    index_params: IndexParams,
) -> Dataset {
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
            None => {
                let params = WriteParams {
                    session: Some(session.clone()),
                    ..Default::default()
                };
                let written = Dataset::write(reader, "memory://", Some(params)).await;
                dataset = Some(written.unwrap());
            }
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

/// The ids of the `k` nearest rows with label 1 for each query. The search begins
/// with `initial_nprobes` partitions per segment, or lets Auto decide.
async fn nearest_ids(
    dataset: &Dataset,
    queries: &dyn Array,
    k: usize,
    initial_nprobes: Option<usize>,
    use_index: bool,
) -> Vec<Vec<i32>> {
    let mut scanner = dataset.scan();
    scanner
        .nearest("vec", queries, k)
        .unwrap()
        .use_index(use_index);
    if let Some(initial_nprobes) = initial_nprobes {
        // No more than these, whatever the filter passes.
        scanner
            .minimum_nprobes(initial_nprobes)
            .search_effort(0.0)
            .unwrap();
    }
    scanner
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
    assert_finds_the_nearest_rows(&dataset, Some(minimum_nprobes)).await;
}

/// Compare the index with a flat search, for a single query and for a batch.
async fn assert_finds_the_nearest_rows(dataset: &Dataset, initial_nprobes: Option<usize>) {
    let k = 4;
    let query = vectors([0.0]).value(0);
    let expected = nearest_ids(dataset, &query, k, initial_nprobes, false).await;
    assert_eq!(expected[0].len(), k);
    assert_eq!(
        nearest_ids(dataset, &query, k, initial_nprobes, true).await,
        expected
    );

    let batch = vectors([0.0, 0.5]);
    let expected = nearest_ids(dataset, &batch, k, initial_nprobes, false).await;
    assert_eq!(expected.len(), 2);
    assert_eq!(
        nearest_ids(dataset, &batch, k, initial_nprobes, true).await,
        expected
    );
}

/// The filter passes no row near the query, but most of those farther away. The
/// first partition that holds matches has more than `k`, on its far side, and the
/// next one has nearer ones. Auto must not stop between the two.
#[rstest]
#[case::one_segment(1, 5)]
// Each segment holds half of the rows that are nearer than the matches. One that
// went by its own rows alone would stop too early.
#[case::two_segments(2, 7)]
#[tokio::test]
async fn test_filter_on_other_clusters_finds_the_nearest_rows(
    #[case] num_segments: usize,
    #[case] first_match: usize,
    #[values(ivf_flat, ivf_hnsw)] index_params: IndexParams,
) {
    // Rows begin at the centroid and extend to the right: on the right of the
    // query they are farther than the centroid, and on the left nearer.
    let mut clusters = vec![(0.0, 0)];
    for i in 1..20 {
        let label = i32::from(i >= first_match);
        let x = i as f32 * 10.0;
        clusters.extend([(x, label), (-x - 0.03, label)]);
    }
    let segments: Vec<_> = (0..num_segments)
        .map(|segment| (segment as f32 * 0.005, clusters.clone()))
        .collect();
    let dataset = write_segments(&segments, index_params).await;
    assert_finds_the_nearest_rows(&dataset, None).await;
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

/// A session that keeps no index partition and has read memory for one byte, so
/// every partition that is read has to wait until another query returns its memory.
fn session_without_memory() -> Arc<Session> {
    let session = Session::default().with_read_memory_limit(1);
    session.set_index_cache_capacity(0).unwrap();
    Arc::new(session)
}

/// Prefilter that passes every row, and notes the memory that is reserved in the read
/// budget and in the task's pool while it is applied.
struct ReservedWhileFiltering {
    budget: Arc<ReadMemoryBudget>,
    pool: Arc<dyn MemoryPool>,
    reserved: Mutex<Vec<(u64, usize)>>,
}

#[async_trait]
impl PreFilter for ReservedWhileFiltering {
    async fn wait_for_ready(&self) -> Result<()> {
        Ok(())
    }

    fn is_empty(&self) -> bool {
        false
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        let reserved = (self.budget.reserved_bytes(), self.pool.reserved());
        self.reserved.lock().unwrap().push(reserved);
        Arc::new(RowAddrMask::all_rows())
    }

    fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        self.mask().selected_indices(row_ids)
    }
}

/// Counting the matches reads the row ids again if no cache keeps them. Like the
/// search, it waits for read memory, and takes it until the rows are counted.
#[rstest]
#[tokio::test]
async fn test_counting_matches_takes_read_memory(
    #[values(ivf_flat, ivf_hnsw, ivf_pq, ivf_rq)] index_params: IndexParams,
    #[values(false, true)] is_pool_limited: bool,
) {
    const NUM_PARTITIONS: usize = 40;
    let clusters = (0..NUM_PARTITIONS).map(|i| (i as f32 * 10.0, 1)).collect();
    let dataset =
        write_segments_in(session_without_memory(), &[(0.0, clusters)], index_params).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let index = dataset
        .open_vector_index("vec", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let budget = dataset.session.read_budget().unwrap();
    let metrics = AnnIndexMetrics::new(&ExecutionPlanMetricsSet::new(), 0)
        .with_read_budget(&dataset.session, &Arc::new(TaskContext::default()));
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let memory = is_pool_limited
        .then(|| SegmentSearchMemory::new(PartitionSearchMemory::for_pool(&pool).unwrap(), &index));
    let filter = Arc::new(ReservedWhileFiltering {
        budget: budget.clone(),
        pool: pool.clone(),
        reserved: Mutex::default(),
    });
    let prefilter: Arc<dyn PreFilter> = filter.clone();
    let count = async |partitions: &[u32]| {
        count_matches(
            &index,
            partitions,
            &prefilter,
            memory.as_ref(),
            &metrics.index_metrics,
        )
        .await
        .unwrap()
    };

    let other_query = budget.reader(QueryId::unique());
    let reservation = other_query.admission().reserve(2).await;
    let partitions: Vec<u32> = (0..NUM_PARTITIONS as u32).collect();
    let counting = count(&partitions);
    tokio::pin!(counting);
    // Only as many partitions as can be counted at once are in memory.
    let num_waiting = get_num_compute_intensive_cpus().clamp(1, NUM_PARTITIONS);
    let all_wait = async {
        while budget.waiting_readers() < num_waiting {
            tokio::task::yield_now().await;
        }
    };
    tokio::select! {
        biased;
        counts = &mut counting => panic!("{counts:?} counted without read memory"),
        _ = all_wait => {}
    }
    assert_eq!(budget.waiting_readers(), num_waiting);
    drop(reservation);
    assert_eq!(counting.await, [ROWS_PER_CLUSTER; NUM_PARTITIONS]);

    filter.reserved.lock().unwrap().clear();
    assert_eq!(count(&[0]).await, [ROWS_PER_CLUSTER]);
    let (read_bytes, pool_bytes) = filter.reserved.lock().unwrap()[0];
    let row_id_bytes = ROWS_PER_CLUSTER * size_of::<u64>();
    if is_pool_limited {
        // This reservation replaces the one in the read budget.
        assert!(pool_bytes >= row_id_bytes, "{pool_bytes} bytes reserved");
    } else {
        assert!(
            read_bytes >= row_id_bytes as u64,
            "{read_bytes} bytes reserved"
        );
    }
    assert_eq!((budget.reserved_bytes(), pool.reserved()), (0, 0));
}

/// The readers of a query share the memory it may take beyond the limit, so a search
/// ends even if no partition fits.
#[rstest]
#[tokio::test]
async fn test_filtered_search_ends_without_read_memory(
    #[values(ivf_flat, ivf_hnsw)] index_params: IndexParams,
) {
    let clusters: Vec<_> = (0..20)
        .map(|i| (i as f32 * 10.0, i32::from(i >= 5)))
        .collect();
    let segments = [(0.0, clusters.clone()), (0.005, clusters)];
    let dataset = write_segments_in(session_without_memory(), &segments, index_params).await;
    assert_finds_the_nearest_rows(&dataset, None).await;
    assert_eq!(dataset.session.read_budget().unwrap().reserved_bytes(), 0);
}
