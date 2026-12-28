// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! End-to-end tests for Int8 IVF partition splitting and joining.

use super::*;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use arrow_array::Int64Array;

#[derive(Clone, Copy)]
enum Int8RebalanceCase {
    IvfPqL2,
    IvfHnswPqL2,
    IvfRqDot,
}

impl Int8RebalanceCase {
    fn metric(self) -> MetricType {
        match self {
            Self::IvfRqDot => MetricType::Dot,
            Self::IvfPqL2 | Self::IvfHnswPqL2 => MetricType::L2,
        }
    }

    fn build_params(self, ivf: IvfBuildParams) -> VectorIndexParams {
        let mut pq = PQBuildParams::new(8, 4);
        pq.max_iters = 10;
        let hnsw = HnswBuildParams::default().num_edges(16).ef_construction(50);
        match self {
            Self::IvfPqL2 => VectorIndexParams::with_ivf_pq_params(self.metric(), ivf, pq),
            Self::IvfHnswPqL2 => {
                VectorIndexParams::with_ivf_hnsw_pq_params(self.metric(), ivf, hnsw, pq)
            }
            Self::IvfRqDot => {
                VectorIndexParams::with_ivf_rq_params(self.metric(), ivf, RQBuildParams::default())
            }
        }
    }
}

const INT8_DIM: usize = 16;

/// Vectors near `[40; 16]`. Their negations are near `[-40; 16]`.
fn int8_vector(index: usize) -> Vec<i8> {
    (0..INT8_DIM)
        .map(|d| {
            let mut x = ((index as u32).wrapping_add(1)).wrapping_mul(0x9e37_79b9)
                ^ ((d as u32).wrapping_add(1)).wrapping_mul(0x85eb_ca6b);
            x ^= x >> 16;
            x = x.wrapping_mul(0x7feb_352d);
            x ^= x >> 15;
            (x % 61) as i8 + 10
        })
        .collect()
}

fn negated(vector: Vec<i8>) -> Vec<i8> {
    vector.into_iter().map(|value| -value).collect()
}

fn int8_schema() -> Arc<Schema> {
    let item = Arc::new(Field::new("item", DataType::Int8, true));
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(item, INT8_DIM as i32),
            true,
        ),
    ]))
}

fn make_int8_batch(schema: &Arc<Schema>, start_id: i64, rows: Vec<Vec<i8>>) -> RecordBatch {
    let dim = INT8_DIM;
    let total = rows.len() + 4;
    let mut vals = Vec::with_capacity(total * dim);
    let mut valid = vec![true; rows.len()];
    for row in rows {
        vals.extend(row.into_iter().map(Some));
    }
    // Two row-level nulls and two child-element nulls.
    vals.extend(std::iter::repeat_n(Some(0_i8), 2 * dim));
    valid.extend([false, false]);
    for k in 0..2_i8 {
        vals.push(None);
        vals.extend(std::iter::repeat_n(Some(10 + k), dim - 1));
        valid.push(true);
    }
    let fsl = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Int8, true)),
        dim as i32,
        Arc::new(Int8Array::from(vals)),
        Some(NullBuffer::from(valid)),
    )
    .unwrap();
    let ids = Int64Array::from_iter_values(start_id..start_id + total as i64);
    RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(fsl)]).unwrap()
}

/// Write `rows` and index them with one centroid near the vectors and one near
/// their negations, so the partition sizes do not depend on k-means.
async fn indexed_int8_dataset(
    schema: &Arc<Schema>,
    rows: Vec<Vec<i8>>,
    case: Int8RebalanceCase,
    stable_row_ids: bool,
) -> Dataset {
    let batch = make_int8_batch(schema, 0, rows);
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 150,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(ds.get_fragments().len(), 2);

    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values(
            std::iter::repeat_n(40.0_f32, INT8_DIM).chain(std::iter::repeat_n(-40.0_f32, INT8_DIM)),
        ),
        INT8_DIM as i32,
    )
    .unwrap();
    let mut ivf = IvfBuildParams::try_with_centroids(2, Arc::new(centroids)).unwrap();
    // Split above 400 rows, join below 25.
    ivf.target_partition_size = Some(100);
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vector_idx".into()),
        &case.build_params(ivf),
        false,
    )
    .await
    .unwrap();
    assert_eq!(open_int8_partitions(&ds).await, 2);
    ds
}

async fn open_int8_partitions(ds: &Dataset) -> usize {
    let segs = ds.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(segs.len(), 1);
    let idx = ds
        .open_vector_index("vector", &segs[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let centroids = idx.ivf_model().centroids_array().unwrap();
    assert_eq!(centroids.value_type(), DataType::Float32);
    idx.ivf_model().num_partitions()
}

async fn assert_int8_recall(
    ds: &Dataset,
    metric: MetricType,
    queries: Vec<Vec<i8>>,
    k: usize,
    nprobes: usize,
    deleted_id: Option<i64>,
) {
    let (mut hits, mut total) = (0usize, 0usize);
    for q in queries.into_iter().map(Int8Array::from) {
        let mut exact_scan = ds.scan();
        exact_scan
            .nearest("vector", &q, k)
            .unwrap()
            .distance_metric(metric)
            .use_index(false)
            .project(&["id"])
            .unwrap();
        let exact = exact_scan.try_into_batch().await.unwrap();
        let exact_ids: HashSet<i64> = exact["id"]
            .as_primitive::<arrow_array::types::Int64Type>()
            .values()
            .iter()
            .copied()
            .collect();

        let mut scan = ds.scan();
        scan.nearest("vector", &q, k)
            .unwrap()
            .distance_metric(metric)
            .minimum_nprobes(nprobes)
            .ef(64)
            // Rank by exact distance: this checks where the rows went, not the codes.
            .refine(4)
            .use_index(true)
            .project(&["id"])
            .unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ANNIvfPartition"), "{plan}");
        let indexed = scan.try_into_batch().await.unwrap();
        let ids = indexed["id"]
            .as_primitive::<arrow_array::types::Int64Type>()
            .values();
        assert_eq!(ids.len(), exact_ids.len());
        let unique_ids: HashSet<i64> = ids.iter().copied().collect();
        assert_eq!(unique_ids.len(), ids.len(), "duplicate rows: {ids:?}");
        if let Some(deleted_id) = deleted_id {
            assert!(!unique_ids.contains(&deleted_id), "deleted row returned");
        }
        hits += ids.iter().filter(|id| exact_ids.contains(id)).count();
        total += exact_ids.len();
    }
    let recall = hits as f64 / total.max(1) as f64;
    assert!(
        recall >= 0.5,
        "expected recall >= 0.5 after Int8 rebalance, got {recall:.3} ({hits}/{total})"
    );
}

#[rstest]
#[case::ivf_pq_l2(Int8RebalanceCase::IvfPqL2, false)]
#[case::ivf_hnsw_pq_l2(Int8RebalanceCase::IvfHnswPqL2, false)]
#[case::ivf_rq_dot(Int8RebalanceCase::IvfRqDot, false)]
#[case::ivf_pq_l2_stable_row_id(Int8RebalanceCase::IvfPqL2, true)]
#[tokio::test]
async fn test_optimize_int8_splits_partition(
    #[case] case: Int8RebalanceCase,
    #[case] stable_row_ids: bool,
) {
    let schema = int8_schema();
    let mut rows: Vec<_> = (0..222).map(int8_vector).collect();
    rows.extend((222..296).map(|i| negated(int8_vector(i))));
    let mut ds = indexed_int8_dataset(&schema, rows, case, stable_row_ids).await;

    // The first partition grows from about 222 rows to 582.
    let more = make_int8_batch(&schema, 300, (300..660).map(int8_vector).collect());
    ds.append(
        RecordBatchIterator::new(vec![Ok(more)], schema.clone()),
        None,
    )
    .await
    .unwrap();
    assert_eq!(ds.get_fragments().len(), 3);
    ds.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let partitions = open_int8_partitions(&ds).await;
    assert!(partitions > 2, "no split, {partitions} partitions");

    let mut queries: Vec<_> = [0, 1, 300, 301].map(int8_vector).to_vec();
    queries.push(negated(int8_vector(222)));
    assert_int8_recall(&ds, case.metric(), queries, 10, partitions, None).await;
}

#[rstest]
#[case::ivf_pq_l2(Int8RebalanceCase::IvfPqL2, false)]
#[case::ivf_hnsw_pq_l2(Int8RebalanceCase::IvfHnswPqL2, false)]
#[case::ivf_rq_dot(Int8RebalanceCase::IvfRqDot, false)]
#[case::ivf_pq_l2_stable_row_id(Int8RebalanceCase::IvfPqL2, true)]
#[tokio::test]
async fn test_optimize_int8_joins_partition(
    #[case] case: Int8RebalanceCase,
    #[case] stable_row_ids: bool,
) {
    let schema = int8_schema();
    let mut rows: Vec<_> = (0..260).map(int8_vector).collect();
    rows.extend((260..264).map(|i| negated(int8_vector(i))));
    let mut ds = indexed_int8_dataset(&schema, rows, case, stable_row_ids).await;

    // Three rows are left in the second partition.
    ds.delete("id = 263").await.unwrap();
    if !stable_row_ids {
        compact_files(&mut ds, CompactionOptions::default(), None)
            .await
            .unwrap();
    }
    ds.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(open_int8_partitions(&ds).await, 1);

    let mut queries: Vec<_> = [0, 1].map(int8_vector).to_vec();
    queries.extend([260, 261, 262].map(|i| negated(int8_vector(i))));
    assert_int8_recall(&ds, case.metric(), queries, 3, 1, Some(263)).await;
}
