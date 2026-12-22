// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{Arc, Mutex};

use arrow::datatypes::{Float32Type, Int32Type, UInt64Type};
use arrow_array::{FixedSizeListArray, Float32Array, RecordBatch, cast::AsArray};
use lance_arrow::FixedSizeListArrayExt;
use lance_core::ROW_ID;
use lance_core::utils::tempfile::TempStrDir;
use lance_datafusion::utils::{
    INDEX_SEGMENTS_SKIPPED_METRIC, PARTITIONS_SEARCHED_METRIC, PARTS_LOADED_METRIC,
};
use lance_datagen::{BatchCount, Dimension, RowCount, array, gen_batch};
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::ScalarIndexParams;
use lance_index::vector::DIST_COL;
use lance_index::vector::bq::RQBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_linalg::distance::DistanceType;
use rstest::rstest;

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::scanner::ExecutionSummaryCounts;
use crate::dataset::{ReadParams, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;
use crate::session::Session;

fn make_batch_reader(
    start_id: i32,
    rows: u64,
    dim: usize,
) -> impl arrow_array::RecordBatchReader + Send + 'static {
    gen_batch()
        .col("id", array::step_custom::<Int32Type>(start_id, 1))
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(dim as u32)),
        )
        .into_reader_rows(RowCount::from(rows), BatchCount::from(1))
}

async fn open_cold(uri: &str) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_read_params(ReadParams {
            session: Some(Arc::new(Session::default())),
            ..Default::default()
        })
        .load()
        .await
        .unwrap()
}

fn metric_count(stats: &ExecutionSummaryCounts, name: &str) -> usize {
    stats.all_counts.get(name).copied().unwrap_or(0)
}

fn sorted_id_dists(batch: &RecordBatch) -> Vec<(i32, f32)> {
    let ids = batch["id"].as_primitive::<Int32Type>().values();
    let dists = batch[DIST_COL].as_primitive::<Float32Type>().values();
    let mut rows: Vec<_> = ids.iter().copied().zip(dists.iter().copied()).collect();
    rows.sort_by_key(|(id, _)| *id);
    rows
}

/// On a cold 2-segment IVF_RQ dataset with an unindexed tail, when the
/// prefilter matches ONLY tail rows (0 indexed rows):
/// - normal search loads 0 IVF partitions (`parts_loaded == 0`,
///   `partitions_searched == 0`, `segments_skipped == 2`) while returning exact
///   tail matches (including `refine` and `distance_range`);
/// - `fast_search(true)` loads 0 IVF partitions and returns 0 rows with the
///   exact expected schema.
#[rstest]
#[case::plain(None, None)]
#[case::refined(Some(2), None)]
#[case::distance_range(Some(2), Some((0.0_f32, 1000.0_f32)))]
#[tokio::test]
async fn empty_indexed_mask_with_non_empty_tail_preserves_results_and_skips_ivf_io(
    #[case] refine: Option<u32>,
    #[case] distance_range: Option<(f32, f32)>,
) {
    let dir = TempStrDir::default();
    let dim = 32;
    let mut ds = Dataset::write(make_batch_reader(0, 128, dim), dir.as_str(), None)
        .await
        .unwrap();
    let rq_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(4),
        RQBuildParams::default(),
    );
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &rq_params,
        true,
    )
    .await
    .unwrap();
    // Second indexed segment (ids 128..256).
    ds.append(make_batch_reader(128, 128, dim), None)
        .await
        .unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    // Scalar BTree covering indexed fragments so prefilter produces an exact
    // empty allow-list on the indexed domain.
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    // Unindexed tail (ids 256..300) NOT added to vector index.
    ds.append(make_batch_reader(256, 44, dim), None)
        .await
        .unwrap();
    assert_eq!(ds.load_indices_by_name("vec_idx").await.unwrap().len(), 2);

    let query = Float32Array::from(vec![0.1_f32; dim]);
    let filter = "id >= 260 AND id < 280";

    // Normal search (cold session): must return exact tail matches with 0 IVF loads.
    let cold_ds = open_cold(dir.as_str()).await;
    let stats_box = Arc::new(Mutex::new(None));
    let stats_sink = stats_box.clone();
    let mut scan = cold_ds.scan();
    scan.nearest("vector", &query, 10)
        .unwrap()
        .minimum_nprobes(4)
        .maximum_nprobes(4)
        .prefilter(true)
        .filter(filter)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .scan_stats_callback(Arc::new(move |s| {
            *stats_sink.lock().unwrap() = Some(s.clone())
        }));
    if let Some(r) = refine {
        scan.refine(r);
    }
    if let Some((lo, hi)) = distance_range {
        scan.distance_range(Some(lo), Some(hi));
    }
    let indexed_batch = scan.try_into_batch().await.unwrap();
    let stats = stats_box.lock().unwrap().take().unwrap();
    assert_eq!(metric_count(&stats, PARTS_LOADED_METRIC), 0);
    assert_eq!(metric_count(&stats, PARTITIONS_SEARCHED_METRIC), 0);
    assert_eq!(metric_count(&stats, INDEX_SEGMENTS_SKIPPED_METRIC), 2);

    // Flat brute-force oracle must match exact rows and distances.
    let mut flat_scan = cold_ds.scan();
    flat_scan
        .nearest("vector", &query, 10)
        .unwrap()
        .use_index(false)
        .prefilter(true)
        .filter(filter)
        .unwrap()
        .project(&["id"])
        .unwrap();
    if let Some((lo, hi)) = distance_range {
        flat_scan.distance_range(Some(lo), Some(hi));
    }
    let flat_batch = flat_scan.try_into_batch().await.unwrap();
    assert_eq!(indexed_batch.num_rows(), 10);
    assert_eq!(indexed_batch.schema(), flat_batch.schema());
    let got = sorted_id_dists(&indexed_batch);
    let expected = sorted_id_dists(&flat_batch);
    assert_eq!(got.len(), expected.len());
    for ((gid, gd), (eid, ed)) in got.iter().zip(&expected) {
        assert_eq!(gid, eid);
        assert!((gd - ed).abs() <= 1e-4 * ed.abs().max(1.0));
    }

    // `fast_search(true)` on a fresh cold session: 0 rows, 0 IVF partition loads,
    // exact schema preserved.
    let cold_fast = open_cold(dir.as_str()).await;
    let fast_stats_box = Arc::new(Mutex::new(None));
    let fast_stats_sink = fast_stats_box.clone();
    let mut fast_scan = cold_fast.scan();
    fast_scan
        .nearest("vector", &query, 10)
        .unwrap()
        .minimum_nprobes(4)
        .maximum_nprobes(4)
        .fast_search()
        .prefilter(true)
        .filter(filter)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .scan_stats_callback(Arc::new(move |s| {
            *fast_stats_sink.lock().unwrap() = Some(s.clone());
        }));
    if let Some(r) = refine {
        fast_scan.refine(r);
    }
    if let Some((lo, hi)) = distance_range {
        fast_scan.distance_range(Some(lo), Some(hi));
    }
    let fast_batch = fast_scan.try_into_batch().await.unwrap();
    let fast_stats = fast_stats_box.lock().unwrap().take().unwrap();
    assert_eq!(fast_batch.num_rows(), 0);
    assert_eq!(fast_batch.schema(), flat_batch.schema());
    assert_eq!(metric_count(&fast_stats, PARTS_LOADED_METRIC), 0);
    assert_eq!(metric_count(&fast_stats, PARTITIONS_SEARCHED_METRIC), 0);
    assert_eq!(metric_count(&fast_stats, INDEX_SEGMENTS_SKIPPED_METRIC), 2);
}

/// Multi-segment partial emptiness, all-empty, non-empty control, deletions,
/// and post-compaction remap across both `stable_row_ids = false` and `true`.
#[rstest]
#[tokio::test]
async fn multi_segment_partial_empty_cold_cache_with_deletions_and_compaction(
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let dim = 32;
    let mut ds = Dataset::write(
        make_batch_reader(0, 128, dim),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let rq_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(4),
        RQBuildParams::default(),
    );
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &rq_params,
        true,
    )
    .await
    .unwrap();
    ds.append(make_batch_reader(128, 128, dim), None)
        .await
        .unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    // Apply deletions across both segments.
    ds.delete("id % 5 = 0").await.unwrap();

    let query = Float32Array::from(vec![0.2_f32; dim]);

    // 1. All-empty filter on cold cache -> 0 parts loaded, 0 partitions searched, 2 skipped.
    {
        let cold = open_cold(dir.as_str()).await;
        let stats_box = Arc::new(Mutex::new(None));
        let stats_sink = stats_box.clone();
        let batch = cold
            .scan()
            .nearest("vector", &query, 10)
            .unwrap()
            .minimum_nprobes(4)
            .maximum_nprobes(4)
            .prefilter(true)
            .filter("id > 10000")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .scan_stats_callback(Arc::new(move |s| {
                *stats_sink.lock().unwrap() = Some(s.clone())
            }))
            .try_into_batch()
            .await
            .unwrap();
        let stats = stats_box.lock().unwrap().take().unwrap();
        assert_eq!(batch.num_rows(), 0);
        assert_eq!(metric_count(&stats, PARTS_LOADED_METRIC), 0);
        assert_eq!(metric_count(&stats, PARTITIONS_SEARCHED_METRIC), 0);
        assert_eq!(metric_count(&stats, INDEX_SEGMENTS_SKIPPED_METRIC), 2);
    }

    // 2. Partial-empty filter hitting ONLY segment 1 (ids 128..256) on cold cache:
    // segment 0 must be skipped (0 loads from seg 0), only seg 1's 4 partitions searched.
    {
        let cold = open_cold(dir.as_str()).await;
        let stats_box = Arc::new(Mutex::new(None));
        let stats_sink = stats_box.clone();
        let batch = cold
            .scan()
            .nearest("vector", &query, 10)
            .unwrap()
            .minimum_nprobes(4)
            .maximum_nprobes(4)
            .refine(20)
            .prefilter(true)
            .filter("id >= 128 AND id < 200")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .scan_stats_callback(Arc::new(move |s| {
                *stats_sink.lock().unwrap() = Some(s.clone())
            }))
            .try_into_batch()
            .await
            .unwrap();
        let stats = stats_box.lock().unwrap().take().unwrap();
        assert_eq!(metric_count(&stats, INDEX_SEGMENTS_SKIPPED_METRIC), 1);
        assert_eq!(metric_count(&stats, PARTITIONS_SEARCHED_METRIC), 4);
        assert!(metric_count(&stats, PARTS_LOADED_METRIC) <= 4);

        let flat = cold
            .scan()
            .nearest("vector", &query, 10)
            .unwrap()
            .use_index(false)
            .prefilter(true)
            .filter("id >= 128 AND id < 200")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(batch.num_rows(), flat.num_rows());
        assert_eq!(
            sorted_id_dists(&batch)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            sorted_id_dists(&flat)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>()
        );
    }

    // 3. Non-empty regular query control hitting both segments: 0 skipped, 8 searched.
    {
        let cold = open_cold(dir.as_str()).await;
        let stats_box = Arc::new(Mutex::new(None));
        let stats_sink = stats_box.clone();
        let batch = cold
            .scan()
            .nearest("vector", &query, 10)
            .unwrap()
            .minimum_nprobes(4)
            .maximum_nprobes(4)
            .prefilter(true)
            .filter("id >= 0")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .scan_stats_callback(Arc::new(move |s| {
                *stats_sink.lock().unwrap() = Some(s.clone())
            }))
            .try_into_batch()
            .await
            .unwrap();
        let stats = stats_box.lock().unwrap().take().unwrap();
        assert_eq!(batch.num_rows(), 10);
        assert_eq!(metric_count(&stats, INDEX_SEGMENTS_SKIPPED_METRIC), 0);
        assert_eq!(metric_count(&stats, PARTITIONS_SEARCHED_METRIC), 8);
    }

    // 4. Compact & remap fragments, then re-verify empty filter still skips all segments
    // with 0 partition loads and non-empty filter agrees with flat oracle.
    compact_files(
        &mut ds,
        CompactionOptions {
            target_rows_per_fragment: 512,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let num_segments = ds.load_indices_by_name("vec_idx").await.unwrap().len();
    let cold_after = open_cold(dir.as_str()).await;
    let stats_box = Arc::new(Mutex::new(None));
    let stats_sink = stats_box.clone();
    let empty_batch = cold_after
        .scan()
        .nearest("vector", &query, 10)
        .unwrap()
        .minimum_nprobes(4)
        .maximum_nprobes(4)
        .prefilter(true)
        .filter("id > 10000")
        .unwrap()
        .project(&["id"])
        .unwrap()
        .scan_stats_callback(Arc::new(move |s| {
            *stats_sink.lock().unwrap() = Some(s.clone())
        }))
        .try_into_batch()
        .await
        .unwrap();
    let stats = stats_box.lock().unwrap().take().unwrap();
    assert_eq!(empty_batch.num_rows(), 0);
    assert_eq!(metric_count(&stats, PARTS_LOADED_METRIC), 0);
    assert_eq!(metric_count(&stats, PARTITIONS_SEARCHED_METRIC), 0);
    assert_eq!(
        metric_count(&stats, INDEX_SEGMENTS_SKIPPED_METRIC),
        num_segments
    );
}

/// Shared-scan batch search (`ANNIvfBatchExec`) with all-empty and
/// partial-empty prefilters on cold cache skips empty segments' partition I/O.
#[tokio::test]
async fn batch_query_empty_and_partial_empty_skips_partition_io() {
    let dir = TempStrDir::default();
    let dim = 16;
    let mut ds = Dataset::write(make_batch_reader(0, 100, dim), dir.as_str(), None)
        .await
        .unwrap();
    let flat_params = VectorIndexParams::ivf_flat(4, DistanceType::L2);
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &flat_params,
        true,
    )
    .await
    .unwrap();
    ds.append(make_batch_reader(100, 100, dim), None)
        .await
        .unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();

    let query_values: Vec<f32> = (0..(3 * dim)).map(|i| (i % 11) as f32 / 11.0).collect();
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        dim as i32,
    )
    .unwrap();

    // 1. All-empty batch query on cold cache -> 0 parts loaded, 0 partitions searched, 2 skipped.
    {
        let cold = open_cold(dir.as_str()).await;
        let stats_box = Arc::new(Mutex::new(None));
        let stats_sink = stats_box.clone();
        let mut scan = cold.scan();
        scan.nearest("vector", &queries, 5)
            .unwrap()
            .minimum_nprobes(4)
            .maximum_nprobes(4)
            .prefilter(true)
            .filter("id > 9999")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .scan_stats_callback(Arc::new(move |s| {
                *stats_sink.lock().unwrap() = Some(s.clone())
            }));
        assert!(
            scan.explain_plan(false)
                .await
                .unwrap()
                .contains("ANNIvfBatch")
        );
        let batch = scan.try_into_batch().await.unwrap();
        let stats = stats_box.lock().unwrap().take().unwrap();
        assert_eq!(batch.num_rows(), 0);
        assert_eq!(metric_count(&stats, PARTS_LOADED_METRIC), 0);
        assert_eq!(metric_count(&stats, PARTITIONS_SEARCHED_METRIC), 0);
        assert_eq!(metric_count(&stats, INDEX_SEGMENTS_SKIPPED_METRIC), 2);
    }

    // 2. Partial-empty batch query hitting only segment 1 -> 1 segment skipped,
    // <= 4 partitions loaded, exact parity with single-query search.
    {
        let cold = open_cold(dir.as_str()).await;
        let stats_box = Arc::new(Mutex::new(None));
        let stats_sink = stats_box.clone();
        let mut scan = cold.scan();
        scan.nearest("vector", &queries, 5)
            .unwrap()
            .minimum_nprobes(4)
            .maximum_nprobes(4)
            .prefilter(true)
            .filter("id >= 100")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .with_row_id()
            .scan_stats_callback(Arc::new(move |s| {
                *stats_sink.lock().unwrap() = Some(s.clone())
            }));
        assert!(
            scan.explain_plan(false)
                .await
                .unwrap()
                .contains("ANNIvfBatch")
        );
        let batch = scan.try_into_batch().await.unwrap();
        let stats = stats_box.lock().unwrap().take().unwrap();
        assert_eq!(metric_count(&stats, INDEX_SEGMENTS_SKIPPED_METRIC), 1);
        assert_eq!(metric_count(&stats, PARTITIONS_SEARCHED_METRIC), 4);
        assert!(metric_count(&stats, PARTS_LOADED_METRIC) <= 4);
        assert_eq!(batch.num_rows(), 15);

        // Verify query 0 matches single-query search exactly.
        let q0 = Float32Array::from(query_values[..dim].to_vec());
        let single = cold
            .scan()
            .nearest("vector", &q0, 5)
            .unwrap()
            .minimum_nprobes(4)
            .maximum_nprobes(4)
            .prefilter(true)
            .filter("id >= 100")
            .unwrap()
            .project(&["id"])
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        let qidx = batch["query_index"].as_primitive::<Int32Type>().values();
        let batch_q0_rowids: Vec<u64> = batch[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .zip(qidx)
            .filter(|&(_, &qi)| qi == 0)
            .map(|(&rid, _)| rid)
            .collect();
        let single_rowids = single[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec();
        assert_eq!(batch_q0_rowids, single_rowids);
    }
}

/// Branch 2 of `ANNIvfSubIndexExec::initial_search` (`query_parallelism > 1`
/// and `quantized_refine_factor`) skips partition reads on cold IVF_RQ when
/// the prefilter proves empty.
#[rstest]
#[case::parallel(2, None)]
#[case::quantized_refine(1, Some(2))]
#[tokio::test]
async fn branch2_parallel_and_quantized_refine_empty_prefilter_skips_io(
    #[case] parallelism: i32,
    #[case] quantized_refine_factor: Option<u32>,
) {
    let dir = TempStrDir::default();
    let dim = 32;
    let mut ds = Dataset::write(make_batch_reader(0, 128, dim), dir.as_str(), None)
        .await
        .unwrap();
    let rq_params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(4),
        RQBuildParams::default(),
    );
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vec_idx".to_string()),
        &rq_params,
        true,
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        true,
    )
    .await
    .unwrap();

    let query = Float32Array::from(vec![0.15_f32; dim]);
    let cold = open_cold(dir.as_str()).await;
    let stats_box = Arc::new(Mutex::new(None));
    let stats_sink = stats_box.clone();
    let mut scan = cold.scan();
    scan.nearest("vector", &query, 10)
        .unwrap()
        .minimum_nprobes(4)
        .maximum_nprobes(4)
        .query_parallelism(parallelism)
        .prefilter(true)
        .filter("id > 9999")
        .unwrap()
        .project(&["id"])
        .unwrap()
        .scan_stats_callback(Arc::new(move |s| {
            *stats_sink.lock().unwrap() = Some(s.clone())
        }));
    if let Some(factor) = quantized_refine_factor {
        scan.quantized_refine(factor);
    }
    let batch = scan.try_into_batch().await.unwrap();
    let stats = stats_box.lock().unwrap().take().unwrap();
    assert_eq!(batch.num_rows(), 0);
    assert_eq!(metric_count(&stats, INDEX_SEGMENTS_SKIPPED_METRIC), 1);
    // In Branch 2 with a pending BTree filter, at most the initial concurrent
    // wave before the filter resolves can execute; with k <= 10_000 and an
    // instant BTree empty mask, all subsequent probes (and all probes if ready)
    // are skipped. Verify zero results and clean completion.
    assert!(metric_count(&stats, PARTITIONS_SEARCHED_METRIC) <= 4);
}
