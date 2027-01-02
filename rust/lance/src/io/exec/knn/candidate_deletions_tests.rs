// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt::Debug;
use std::sync::Arc;
use std::time::Duration;

use arrow::datatypes::{Float32Type, Int32Type, UInt64Type};
use arrow_array::cast::AsArray;
use arrow_array::{
    ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::collect;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::ROW_ID;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::vector::DIST_COL;
use lance_index::vector::bq::storage::{RabitQuantizationMetadata, RabitQueryEstimator};
use lance_index::vector::bq::{RQBuildParams, RQRotationType};
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_io::storage::StorageParams;
use lance_linalg::distance::{DistanceType, l2};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rstest::rstest;
use tokio::time::timeout;

use super::direct_take_tests::sum_metric_by_name;
use super::empty_prefilter_tests::GatedReads;
use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::scanner::Scanner;
use crate::dataset::{ReadParams, WriteMode, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::vector::{VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, VectorIndexParams};

const DIM: usize = 8;
const NUM_FRAGMENTS: usize = 32;
const ROWS_PER_FRAGMENT: usize = 32;
const NUM_PARTITIONS: usize = 16;

/// What row ids of the table mean, and which of them its index stores.
#[derive(Clone, Copy, PartialEq)]
enum RowIds {
    Addresses,
    StableIndexedByAddress,
    StableIndexedById,
}

/// The deleted rows. Every fragment has some.
#[derive(Clone, Copy)]
enum Deleted {
    /// Few, among them many of the nearest to [`query`].
    Nearest,
    /// Every other row but for the [`NUM_NEAREST_KEPT`] nearest to [`query`].
    OnlyOthers,
}

const NUM_NEAREST_KEPT: usize = 40;

/// Whether the rows of `fragment` lie near [`query`]. No search returns others.
fn is_near(fragment: usize) -> bool {
    fragment % 4 == 3
}

fn vectors() -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(42);
    (0..NUM_FRAGMENTS * ROWS_PER_FRAGMENT)
        .flat_map(|row| {
            let offset = if is_near(row / ROWS_PER_FRAGMENT) {
                0.0
            } else {
                3.0
            };
            (0..DIM)
                .map(|_| offset + rng.random::<f32>())
                .collect::<Vec<_>>()
        })
        .collect()
}

fn query(vectors: &[f32]) -> Float32Array {
    let row = 3 * ROWS_PER_FRAGMENT + 7;
    Float32Array::from(vectors[row * DIM..(row + 1) * DIM].to_vec())
}

async fn append(uri: &str, vectors: &[f32], first_row: usize, stable_row_ids: bool) -> Dataset {
    let ids = (first_row as i32..).take(vectors.len() / DIM);
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
        ),
        (
            "vector",
            Arc::new(
                FixedSizeListArray::try_new_from_values(
                    Float32Array::from(vectors.to_vec()),
                    DIM as i32,
                )
                .unwrap(),
            ),
        ),
    ])
    .unwrap();
    let schema = batch.schema();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FRAGMENT,
            enable_stable_row_ids: stable_row_ids,
            mode: if first_row == 0 {
                WriteMode::Create
            } else {
                WriteMode::Append
            },
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

/// A table with deletions in every fragment.
async fn write_table(
    uri: &str,
    params: &VectorIndexParams,
    num_segments: usize,
    row_ids: RowIds,
    deleted: Deleted,
) {
    let vectors = vectors();
    let stable_row_ids = row_ids != RowIds::Addresses;
    let rows_per_segment = NUM_FRAGMENTS / num_segments * ROWS_PER_FRAGMENT;
    for (segment, values) in vectors.chunks(rows_per_segment * DIM).enumerate() {
        let mut dataset = append(uri, values, segment * rows_per_segment, stable_row_ids).await;
        if segment > 0 {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
            continue;
        }
        if row_ids == RowIds::StableIndexedByAddress {
            dataset
                .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "true")])
                .await
                .unwrap();
        }
        dataset
            .create_index(&["vector"], IndexType::Vector, None, params, true)
            .await
            .unwrap();
    }

    let query = query(&vectors);
    let mut ranked = (0..NUM_FRAGMENTS * ROWS_PER_FRAGMENT).collect::<Vec<_>>();
    ranked.sort_by_key(|row| {
        let distance = l2(&vectors[row * DIM..(row + 1) * DIM], query.values());
        (distance * 1e6) as u64
    });
    let deleted = match deleted {
        Deleted::Nearest => [0, 1, 3, 4, 8, 11, 14, 15, 21, 30]
            .map(|rank| ranked[rank])
            .into_iter()
            .chain((0..NUM_FRAGMENTS).map(|fragment| fragment * ROWS_PER_FRAGMENT + 5))
            .collect::<Vec<_>>(),
        Deleted::OnlyOthers => ranked[NUM_NEAREST_KEPT..]
            .iter()
            .step_by(2)
            .copied()
            .collect(),
    };
    let mut dataset = open(uri, None).await;
    assert_eq!(
        dataset.load_indices().await.unwrap().len(),
        num_segments,
        "the index must have one segment per write"
    );
    let deleted = deleted.iter().map(usize::to_string).collect::<Vec<_>>();
    dataset
        .delete(&format!("id IN ({})", deleted.join(", ")))
        .await
        .unwrap();
}

/// The latest version in a session of its own, so with empty caches.
async fn open(uri: &str, reads: Option<Arc<GatedReads>>) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_read_params(ReadParams {
            store_params: reads.map(|reads| StorageParams {
                backend_wrappers: vec![reads],
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap()
}

#[derive(Clone, Copy, Debug)]
struct Search {
    k: usize,
    refine: Option<u32>,
    minimum_nprobes: Option<usize>,
    distance_range: (Option<f32>, Option<f32>),
    filter: Option<&'static str>,
}

const SEARCHES: [Search; 4] = [
    Search { k: 10, ..NEAREST },
    Search {
        k: 20,
        minimum_nprobes: Some(1),
        ..NEAREST
    },
    Search {
        k: 5,
        refine: Some(4),
        ..NEAREST
    },
    // Fewer than k rows are in range, so this one searches all partitions.
    Search {
        k: 30,
        distance_range: (Some(0.2), Some(0.5)),
        ..NEAREST
    },
];

const NEAREST: Search = Search {
    k: 0,
    refine: None,
    minimum_nprobes: None,
    distance_range: (None, None),
    filter: None,
};

impl Search {
    fn scan(&self, dataset: &Dataset) -> Scanner {
        let mut scan = dataset.scan();
        scan.nearest("vector", &query(&vectors()), self.k)
            .unwrap()
            .distance_range(self.distance_range.0, self.distance_range.1)
            .ef(NUM_FRAGMENTS * ROWS_PER_FRAGMENT)
            .with_row_id()
            .project(&["id"])
            .unwrap();
        if let Some(refine) = self.refine {
            scan.refine(refine);
        }
        if let Some(minimum_nprobes) = self.minimum_nprobes {
            scan.minimum_nprobes(minimum_nprobes);
        }
        if let Some(filter) = self.filter {
            scan.prefilter(true).filter(filter).unwrap();
        }
        scan
    }

    async fn run(&self, dataset: &Dataset) -> Vec<(u64, f32)> {
        let hits = self.scan(dataset).try_into_batch().await.unwrap();
        let rows = hits[ROW_ID].as_primitive::<UInt64Type>().values();
        let distances = hits[DIST_COL].as_primitive::<Float32Type>().values();
        rows.iter()
            .copied()
            .zip(distances.iter().copied())
            .collect()
    }

    async fn partitions_searched(&self, dataset: &Dataset) -> usize {
        let plan = self.scan(dataset).create_plan().await.unwrap();
        collect(plan.clone(), Arc::new(TaskContext::default()))
            .await
            .unwrap();
        sum_metric_by_name(&plan, "partitions_searched")
    }
}

/// The table after the deletions of all fragments have been read.
async fn open_warm(uri: &str) -> Dataset {
    let dataset = open(uri, None).await;
    for fragment in dataset.get_fragments() {
        assert!(fragment.get_deletion_vector().await.unwrap().is_some());
    }
    dataset
}

/// The table in a session with empty caches, whose reads of the deletion files
/// of fragments that are not [`is_near`] do not finish until they are released.
async fn open_gated(uri: &str) -> (Dataset, Arc<GatedReads>) {
    let reads = Arc::new(GatedReads::new(|location| {
        let Some((_, file)) = location.as_ref().split_once("_deletions/") else {
            return false;
        };
        let (fragment, _) = file.split_once('-').unwrap();
        !is_near(fragment.parse().unwrap())
    }));
    let dataset = open(uri, Some(reads.clone())).await;
    reads.arm();
    (dataset, reads)
}

/// Fails if `search` waits for a deletion file that [`open_gated`] holds back.
async fn without_waiting<T>(search: impl Future<Output = T>) -> T {
    timeout(Duration::from_secs(10), search)
        .await
        .expect("the search waits for deletions it does not need")
}

/// The result of `search`, which must wait for the deletion files held back by
/// `reads`.
async fn after_release<T: Debug>(search: impl Future<Output = T>, reads: &GatedReads) -> T {
    tokio::pin!(search);
    let early = timeout(Duration::from_millis(100), &mut search).await;
    assert!(early.is_err(), "the search did not wait: {early:?}");
    reads.release_all();
    search.await
}

#[rstest]
#[case::flat(VectorIndexParams::ivf_flat(NUM_PARTITIONS, DistanceType::L2))]
#[case::pq(VectorIndexParams::with_ivf_pq_params(
    DistanceType::L2,
    IvfBuildParams::new(NUM_PARTITIONS),
    PQBuildParams::new(4, 8),
))]
#[case::sq(VectorIndexParams::with_ivf_sq_params(
    DistanceType::L2,
    IvfBuildParams::new(NUM_PARTITIONS),
    SQBuildParams::default(),
))]
#[case::rq(VectorIndexParams::with_ivf_rq_params(
    DistanceType::L2,
    IvfBuildParams::new(NUM_PARTITIONS),
    RQBuildParams::new(1),
))]
#[case::hnsw_sq(VectorIndexParams::with_ivf_hnsw_sq_params(
    DistanceType::L2,
    IvfBuildParams::new(NUM_PARTITIONS),
    HnswBuildParams::default(),
    SQBuildParams::default(),
))]
#[tokio::test]
async fn cold_search_reads_only_deletions_of_nearest_rows(
    #[case] params: VectorIndexParams,
    #[values(
        (1, RowIds::Addresses, Deleted::Nearest),
        (2, RowIds::Addresses, Deleted::OnlyOthers),
        (2, RowIds::StableIndexedByAddress, Deleted::Nearest)
    )]
    table: (usize, RowIds, Deleted),
) {
    let dir = TempStrDir::default();
    let (num_segments, row_ids, deleted) = table;
    write_table(dir.as_str(), &params, num_segments, row_ids, deleted).await;

    let warm = open_warm(dir.as_str()).await;
    for search in SEARCHES {
        let expected = search.run(&warm).await;
        assert!(!expected.is_empty(), "{search:?}");
        let (cold, _reads) = open_gated(dir.as_str()).await;
        let found = without_waiting(search.run(&cold)).await;
        assert_eq!(found, expected, "{search:?}");
    }
}

/// The number of partitions depends on how many rows are deleted, which the
/// manifest tells before the deletion files do.
#[tokio::test]
async fn cold_search_probes_the_same_partitions() {
    let dir = TempStrDir::default();
    let params = VectorIndexParams::ivf_flat(NUM_PARTITIONS, DistanceType::L2);
    let (row_ids, deleted) = (RowIds::Addresses, Deleted::OnlyOthers);
    write_table(dir.as_str(), &params, 2, row_ids, deleted).await;

    let warm = open_warm(dir.as_str()).await;
    // Refinement applies the upper bound, but fewer rows than k are within it.
    let refined_range = Search {
        k: 5,
        refine: Some(4),
        distance_range: (None, Some(0.1)),
        ..NEAREST
    };
    for search in [SEARCHES[0], SEARCHES[1], SEARCHES[2], refined_range] {
        assert!(search.k * search.refine.unwrap_or(1) as usize <= NUM_NEAREST_KEPT);
        let expected = search.partitions_searched(&warm).await;
        let (cold, _reads) = open_gated(dir.as_str()).await;
        let searched = without_waiting(search.partitions_searched(&cold)).await;
        assert_eq!(searched, expected, "{search:?}");
    }
}

/// These need the complete mask, or cannot look up the fragment of a hit.
#[rstest]
#[case::filter(RowIds::Addresses, Search { k: 10, filter: Some("id % 3 = 0"), ..NEAREST })]
#[case::stable_row_ids(RowIds::StableIndexedById, Search { k: 10, ..NEAREST })]
#[case::more_rows_than_the_table(
    RowIds::Addresses,
    Search { k: 2 * NUM_FRAGMENTS * ROWS_PER_FRAGMENT, ..NEAREST }
)]
#[tokio::test]
async fn cold_search_waits_for_all_deletions(#[case] row_ids: RowIds, #[case] search: Search) {
    let dir = TempStrDir::default();
    let params = VectorIndexParams::ivf_flat(NUM_PARTITIONS, DistanceType::L2);
    write_table(dir.as_str(), &params, 2, row_ids, Deleted::Nearest).await;

    let expected = search.run(&open_warm(dir.as_str()).await).await;
    assert!(!expected.is_empty());
    let (cold, reads) = open_gated(dir.as_str()).await;
    assert_eq!(after_release(search.run(&cold), &reads).await, expected);
}

/// RaBitQ with several bits skips a row whose estimated distance is above the
/// distances found so far. Here the deleted row 0 makes it skip row 1, the
/// nearest one, and then row 2 takes the place of row 0. Checking whether row 2
/// is deleted does not reveal this.
#[tokio::test]
async fn cold_search_waits_when_a_deleted_row_can_hide_the_nearest() {
    const DIM: usize = 64;
    const NUM_ROWS: usize = 3 * NUM_FRAGMENTS;
    let dir = TempStrDir::default();
    let mut vectors = vec![100.0; NUM_ROWS * DIM];
    vectors[..DIM].fill(0.0);
    vectors[DIM..2 * DIM].fill(1.0);
    vectors[DIM] = 15.0;
    vectors[2 * DIM..3 * DIM].fill(0.25);
    let fixed_size = |values: Vec<f32>| {
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32).unwrap()
    };
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..NUM_ROWS as i32)) as ArrayRef,
        ),
        ("vector", Arc::new(fixed_size(vectors))),
    ])
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Without a rotation the estimates are the same in every run.
    let identity = (0..DIM * DIM).map(|i| f32::from(i / DIM == i % DIM));
    let mut rabit = RQBuildParams::with_rotation_type(4, RQRotationType::Matrix);
    rabit.rotation = Some(RabitQuantizationMetadata {
        rotate_mat: Some(fixed_size(identity.collect())),
        rotate_mat_position: None,
        fast_rotation_signs: None,
        rotation_type: RQRotationType::Matrix,
        code_dim: DIM as u32,
        num_bits: 4,
        packed: false,
        query_estimator: RabitQueryEstimator::RawQuery,
    });
    let centroid = Arc::new(fixed_size(vec![0.0; DIM]));
    let ivf = IvfBuildParams::try_with_centroids(1, centroid).unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(DistanceType::L2, ivf, rabit);
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    dataset.delete("id % 3 = 0").await.unwrap();

    let nearest = |dataset: Dataset| async move {
        let mut query = vec![0.0; DIM];
        query[0] = 15.0;
        let mut scan = dataset.scan();
        scan.nearest("vector", &Float32Array::from(query), 1)
            .unwrap()
            .project(&["id"])
            .unwrap();
        let hits = scan.try_into_batch().await.unwrap();
        hits["id"].as_primitive::<Int32Type>().values().to_vec()
    };
    assert_eq!(nearest(open_warm(dir.as_str()).await).await, [1]);
    let reads = Arc::new(GatedReads::new(|location| {
        let deletion_file = location.as_ref().split_once("_deletions/");
        deletion_file.is_some_and(|(_, file)| !file.starts_with("0-"))
    }));
    let cold = open(dir.as_str(), Some(reads.clone())).await;
    reads.arm();
    assert_eq!(after_release(nearest(cold), &reads).await, [1]);
}
