// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Batch KNN with adaptive nprobes: the shared-scan path must match single-query search.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use arrow::datatypes::Int32Type;
use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Int32Array, RecordBatch,
    RecordBatchIterator, UInt64Array,
};
use arrow_schema::{DataType, Field as ArrowField};
use datafusion::common::tree_node::TreeNode;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::{displayable, projection::ProjectionExec};
use futures::TryStreamExt;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_datafusion::exec::{ExecutionSummaryCounts, execute_plan};
use lance_datafusion::utils::INDEX_SEGMENTS_SKIPPED_METRIC;
use lance_datagen::{BatchCount, Dimension, RowCount, array, gen_batch};
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::ScalarIndexParams;
use lance_index::vector::ApproxMode;
use lance_index::vector::DIST_COL;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::{RQBuildParams, RQRotationType};
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_linalg::distance::MetricType;
use rstest::rstest;

use crate::dataset::scanner::Scanner;
use crate::dataset::scanner::test_dataset::assert_query_index_field;
use crate::dataset::transaction::Operation;
use crate::dataset::{Dataset, WriteDestination, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::vector::{IndexFileVersion, VectorIndexParams};
use crate::io::exec::{ANNIvfSubIndexExec, QUERY_INDEX_COL};
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

const ADAPTIVE_DIM: usize = 8;

const ADAPTIVE_QUERIES: usize = 6;

/// 2,000 random vectors over 4 fragments with a 16-partition index, enough
/// partitions for the adaptive budget and late search to diverge from a
/// fixed probe count. With `is_multi_delta`, 500 more rows are appended and
/// indexed as a second delta.
async fn adaptive_batch_dataset(
    index_type: &str,
    is_multi_delta: bool,
    metric: MetricType,
) -> Dataset {
    adaptive_dataset(index_type, is_multi_delta, metric, 2_000, 16).await
}

/// `num_rows` random vectors over 4 fragments with an index of `num_partitions`.
/// With `is_multi_delta`, 500 more rows are appended and indexed as a second
/// delta.
async fn adaptive_dataset(
    index_type: &str,
    is_multi_delta: bool,
    metric: MetricType,
    num_rows: u32,
    num_partitions: usize,
) -> Dataset {
    let mut dataset = gen_batch()
        .col("i", array::step::<Int32Type>())
        .col(
            "vec",
            array::rand_vec::<Float32Type>(Dimension::from(ADAPTIVE_DIM as u32)),
        )
        .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(num_rows / 4))
        .await
        .unwrap();
    let params = match index_type {
        "IVF_FLAT" => VectorIndexParams::ivf_flat(num_partitions, metric),
        "IVF_PQ" => VectorIndexParams::ivf_pq(num_partitions, 8, 4, metric, 10),
        "IVF_SQ" => VectorIndexParams::with_ivf_sq_params(
            metric,
            IvfBuildParams::new(num_partitions),
            SQBuildParams::default(),
        ),
        "IVF_RQ" => VectorIndexParams::ivf_rq(num_partitions, 8, metric),
        other => panic!("unsupported index type {other}"),
    };
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();
    if is_multi_delta {
        let extra = gen_batch()
            .col("i", array::step_custom::<Int32Type>(num_rows as i32, 1))
            .col(
                "vec",
                array::rand_vec::<Float32Type>(Dimension::from(ADAPTIVE_DIM as u32)),
            )
            .into_reader_rows(RowCount::from(500), BatchCount::from(1));
        dataset.append(extra, None).await.unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert!(dataset.load_indices_by_name("idx").await.unwrap().len() >= 2);
    }
    dataset
}

/// The first `ADAPTIVE_QUERIES` stored vectors, shifted slightly so each
/// query is near (but not exactly on) an indexed row.
async fn adaptive_batch_queries(dataset: &Dataset) -> Vec<f32> {
    let batch = dataset
        .scan()
        .project(&["vec"])
        .unwrap()
        .limit(Some(ADAPTIVE_QUERIES as i64), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    batch["vec"]
        .as_fixed_size_list()
        .values()
        .as_primitive::<Float32Type>()
        .values()
        .iter()
        .map(|v| v + 0.01)
        .collect()
}

fn configure_adaptive_scan(
    scan: &mut Scanner,
    query: &dyn Array,
    k: usize,
    filter: Option<&str>,
    maximum_nprobes: Option<usize>,
    use_index: bool,
) {
    scan.nearest("vec", query, k).unwrap();
    scan.use_index(use_index);
    scan.minimum_nprobes(1);
    if let Some(maximum) = maximum_nprobes {
        scan.maximum_nprobes(maximum);
    }
    if let Some(filter) = filter {
        scan.filter(filter).unwrap();
        scan.prefilter(true);
    }
    scan.project(&["i"]).unwrap();
}

fn rows_for_query(batch: &RecordBatch, query_index: usize) -> RecordBatch {
    let mask = BooleanArray::from_iter(
        batch[QUERY_INDEX_COL]
            .as_primitive::<Int32Type>()
            .iter()
            .map(|value| value.map(|value| value == query_index as i32)),
    );
    arrow::compute::filter_record_batch(batch, &mask).unwrap()
}

fn narrow_filtered_rq_scan(dataset: &Dataset, k: usize) -> Scanner {
    let query = Float32Array::from(vec![0.5; ADAPTIVE_DIM]);
    let mut scan = dataset.scan();
    scan.nearest("vec", &query, k).unwrap();
    scan.nprobes(16).approx_mode(ApproxMode::Accurate);
    scan.with_row_id().project::<&str>(&[]).unwrap();
    scan.filter("i < 80").unwrap().prefilter(true);
    scan
}

#[rstest]
#[tokio::test]
async fn test_narrow_filtered_ivf_rq_exposes_sort_to_external_optimizers(
    #[values(MetricType::L2, MetricType::Cosine)] metric: MetricType,
) {
    let dataset = adaptive_batch_dataset("IVF_RQ", false, metric).await;
    let plan = narrow_filtered_rq_scan(&dataset, 250_000)
        .create_plan()
        .await
        .unwrap();
    // Sophon's UseRemoteAnn locates this parent/child pair.
    assert!(
        plan.exists(
            |node| Ok(node.downcast_ref::<SortExec>().is_some_and(|sort| {
                sort.fetch() == Some(250_000) && sort.input().is::<ANNIvfSubIndexExec>()
            }))
        )
        .unwrap(),
        "{}",
        displayable(plan.as_ref()).indent(false),
    );
    if metric == MetricType::Cosine {
        assert!(
            plan.exists(|node| {
                let Some(projection) = node.downcast_ref::<ProjectionExec>() else {
                    return Ok(false);
                };
                let is_ann_sort = projection
                    .input()
                    .downcast_ref::<SortExec>()
                    .is_some_and(|sort| sort.input().is::<ANNIvfSubIndexExec>());
                Ok(is_ann_sort)
            })
            .unwrap(),
            "{}",
            displayable(plan.as_ref()).indent(false),
        );
    }
}

#[rstest]
#[tokio::test]
async fn test_narrow_filtered_ivf_rq_uses_ordered_block_selection(
    #[values(MetricType::L2, MetricType::Cosine)] metric: MetricType,
) {
    let dataset = adaptive_batch_dataset("IVF_RQ", false, metric).await;
    let scanner = |k| narrow_filtered_rq_scan(&dataset, k);
    let mut large = scanner(250_000);
    large.batch_size(16);
    let batches = large
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(batches.iter().all(|batch| batch.num_rows() <= 16));
    assert!(
        large
            .explain_plan(false)
            .await
            .unwrap()
            .contains("OrderedAnnTopK")
    );
    let stock = execute_plan(
        large.create_plan().await.unwrap(),
        large.execution_options(),
    )
    .unwrap()
    .try_collect::<Vec<_>>()
    .await
    .unwrap();
    let schema = large.schema().await.unwrap();
    let expected = arrow::compute::concat_batches(&schema, &stock).unwrap();
    let page = arrow::compute::concat_batches(&schema, &batches).unwrap();
    assert_eq!(page.num_rows(), 80);
    assert_eq!(page, expected);
    let small = scanner(80);
    assert!(
        !small
            .explain_plan(false)
            .await
            .unwrap()
            .contains("OrderedAnnTopK")
    );

    let mut refined = scanner(250_000);
    refined.refine(2);
    assert!(
        !refined
            .explain_plan(false)
            .await
            .unwrap()
            .contains("OrderedAnnTopK")
    );
    let mut wide = scanner(250_000);
    wide.project(&["i"]).unwrap();
    assert!(
        !wide
            .explain_plan(false)
            .await
            .unwrap()
            .contains("OrderedAnnTopK")
    );
}

#[rstest]
#[case::normal(Some(ApproxMode::Normal), false, CosineSearchTail::None)]
#[case::accurate(Some(ApproxMode::Accurate), false, CosineSearchTail::None)]
#[case::fixed_batch(Some(ApproxMode::Accurate), true, CosineSearchTail::None)]
#[case::qref(None, false, CosineSearchTail::None)]
#[case::qref_appended(None, false, CosineSearchTail::Appended)]
#[case::qref_overlay(None, false, CosineSearchTail::Overlay)]
#[tokio::test]
async fn test_ivf_rq_cosine_scanner_distance_range(
    #[case] approx: Option<ApproxMode>,
    #[case] is_batch: bool,
    #[case] tail: CosineSearchTail,
) {
    const DIM: usize = 32;
    const INDEXED: [f32; 14] = [
        0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.84, 0.67, 0.63, 0.58, 0.54, 0.48, 0.34,
    ];
    const TAIL: [f32; 3] = [0.65, 0.57, 0.38];
    let vectors = |first_coords: &[f32]| {
        let values = first_coords.iter().flat_map(|&x| {
            let mut vector = [0.0; DIM];
            vector[0] = x;
            vector[1] = (1.0 - x * x).sqrt();
            vector
        });
        FixedSizeListArray::try_new_from_values(Float32Array::from_iter_values(values), DIM as i32)
            .unwrap()
    };
    let batch = |first_id: i32, first_coords: &[f32]| {
        RecordBatch::try_from_iter([
            (
                "i",
                Arc::new(Int32Array::from_iter_values(
                    first_id..first_id + first_coords.len() as i32,
                )) as ArrayRef,
            ),
            ("vec", Arc::new(vectors(first_coords))),
        ])
        .unwrap()
    };
    let indexed = batch(0, &INDEXED);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(indexed.clone())], indexed.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let ivf = IvfBuildParams::try_with_centroids(1, Arc::new(vectors(&[0.0]))).unwrap();
    let mut rq = RQBuildParams::with_rotation_type(8, RQRotationType::Fast);
    let mut rotation = RabitQuantizer::new::<Float32Type>(8, DIM as i32)
        .metadata_ref()
        .clone();
    for (i, signs) in rotation
        .fast_rotation_signs
        .as_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *signs = (i * 37 + 19) as u8;
    }
    rq.rotation = Some(rotation);
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::with_ivf_rq_params(MetricType::Cosine, ivf, rq),
            true,
        )
        .await
        .unwrap();
    let mut exact_coordinates = INDEXED.to_vec();
    let expected = match tail {
        CosineSearchTail::None => [8, 9, 10],
        CosineSearchTail::Appended => {
            let tail = batch(INDEXED.len() as i32, &TAIL);
            dataset
                .append(
                    RecordBatchIterator::new([Ok(tail.clone())], tail.schema()),
                    None,
                )
                .await
                .unwrap();
            exact_coordinates.extend(TAIL);
            [8, 14, 9]
        }
        CosineSearchTail::Overlay => {
            let fragment = dataset.get_fragment(0).unwrap();
            let field_id = dataset.schema().field_id("vec").unwrap();
            let mut writer = fragment
                .write_overlay(&dataset.schema().project_by_ids(&[field_id], true))
                .await
                .unwrap();
            writer
                .write_batch(
                    &RecordBatch::try_from_iter([
                        (ROW_ADDR, Arc::new(UInt64Array::from(vec![12])) as ArrayRef),
                        ("vec", Arc::new(vectors(&[0.65]))),
                    ])
                    .unwrap(),
                )
                .await
                .unwrap();
            let group = writer.finish().await.unwrap().unwrap();
            dataset = Dataset::commit(
                WriteDestination::Dataset(Arc::new(dataset.clone())),
                Operation::DataOverlay {
                    groups: vec![group],
                },
                Some(dataset.version().version),
                None,
                None,
                Default::default(),
                false,
            )
            .await
            .unwrap();
            exact_coordinates[12] = 0.65;
            [8, 12, 9]
        }
    };

    let keys = vectors(&[1.0, 1.0]);
    let key = keys.value(0);
    let query: &dyn Array = if is_batch { &keys } else { key.as_ref() };
    let run = |k, lower, upper, approx: Option<ApproxMode>| {
        let mut scan = dataset.scan();
        scan.nearest("vec", query, k).unwrap().nprobes(1);
        scan.distance_range(lower, upper).project(&["i"]).unwrap();
        if let Some(mode) = approx {
            scan.approx_mode(mode);
        } else {
            scan.quantized_refine(4);
        }
        async move {
            if is_batch {
                assert!(
                    scan.explain_plan(false)
                        .await
                        .unwrap()
                        .contains("ANNIvfBatch")
                );
            }
            let result = scan.try_into_batch().await.unwrap();
            if is_batch {
                let first = rows_for_query(&result, 0);
                let second = rows_for_query(&result, 1);
                assert_eq!(first["i"].as_ref(), second["i"].as_ref());
                assert_eq!(first[DIST_COL].as_ref(), second[DIST_COL].as_ref());
                first
            } else {
                result
            }
        }
    };
    let ids = |result: &RecordBatch| result["i"].as_primitive::<Int32Type>().values().to_vec();
    let distances = |result: &RecordBatch| {
        result[DIST_COL]
            .as_primitive::<Float32Type>()
            .values()
            .to_vec()
    };

    // The first eight rows are closer than the lower bound. The indexed heap
    // must admit the next rows before truncating to k.
    let bounded = run(3, Some(0.30), Some(0.50), approx).await;
    assert_eq!(
        ids(&bounded),
        expected,
        "bounded scores: {:?}",
        distances(&bounded)
    );
    for (&id, distance) in expected.iter().zip(distances(&bounded)) {
        assert!((0.30..0.50).contains(&distance));
        let exact = 1.0 - exact_coordinates[id as usize];
        assert!(
            (distance - exact).abs() < 0.01,
            "id={id}: {distance} vs {exact}"
        );
    }

    let upper_only = run(exact_coordinates.len(), None, Some(0.50), approx).await;
    let actual: HashSet<_> = ids(&upper_only).into_iter().collect();
    let expected: HashSet<_> = exact_coordinates
        .iter()
        .enumerate()
        .filter_map(|(id, &x)| (1.0 - x < 0.50).then_some(id as i32))
        .collect();
    assert_eq!(actual, expected);
    assert_eq!(upper_only.num_rows(), expected.len());
    assert!(distances(&upper_only).iter().all(|&score| score < 0.50));

    let all = run(exact_coordinates.len(), None, None, approx).await;
    assert_eq!(all.num_rows(), exact_coordinates.len());
    for (id, distance) in ids(&all).into_iter().zip(distances(&all)) {
        let exact = 1.0 - exact_coordinates[id as usize];
        assert!(
            (distance - exact).abs() < 0.01,
            "id={id}: {distance} vs {exact}"
        );
    }

    // Bounded qref uses Accurate scoring before collecting candidates. Use
    // the same scorer to pick an endpoint free of quantization tolerance.
    if matches!(tail, CosineSearchTail::None) {
        let accurate = run(INDEXED.len(), None, None, Some(ApproxMode::Accurate)).await;
        let edge = distances(&accurate)[8];
        let mode = approx.map(|_| ApproxMode::Accurate);
        let including = run(INDEXED.len(), Some(edge), None, mode).await;
        let excluding = run(INDEXED.len(), None, Some(edge), mode).await;
        assert_eq!(ids(&including), ids(&accurate)[8..]);
        assert_eq!(distances(&including)[0], edge);
        assert_eq!(ids(&excluding), ids(&accurate)[..8]);
    }
}

enum CosineSearchTail {
    None,
    Appended,
    Overlay,
}

enum CosineIndexMetadata {
    Matching,
    Legacy,
    DeclaredFlat,
}

#[rstest]
#[case::pq(IndexType::IvfPq, CosineIndexMetadata::Matching)]
#[case::legacy_pq(IndexType::IvfPq, CosineIndexMetadata::Legacy)]
#[case::pq_declared_flat(IndexType::IvfPq, CosineIndexMetadata::DeclaredFlat)]
#[case::sq(IndexType::IvfSq, CosineIndexMetadata::Matching)]
#[case::hnsw_pq(IndexType::IvfHnswPq, CosineIndexMetadata::Matching)]
#[case::hnsw_pq_declared_flat(IndexType::IvfHnswPq, CosineIndexMetadata::DeclaredFlat)]
#[case::hnsw_sq(IndexType::IvfHnswSq, CosineIndexMetadata::Matching)]
#[tokio::test]
async fn test_cosine_pq_sq_scanner_scales_scores_and_bounds(
    #[case] index_type: IndexType,
    #[case] metadata: CosineIndexMetadata,
) {
    const DIM: usize = 8;
    const X: [f32; 16] = [
        1.0, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.84, 0.67, 0.63, 0.58, 0.54, 0.48, 0.34, 0.20,
        0.05,
    ];
    let vectors = |coordinates: &[f32]| {
        FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter_values(coordinates.iter().flat_map(|&x| {
                let mut vector = [0.0; DIM];
                vector[0] = x;
                vector[1] = (1.0 - x * x).sqrt();
                vector
            })),
            DIM as i32,
        )
        .unwrap()
    };
    let rows = RecordBatch::try_from_iter([("vec", Arc::new(vectors(&X)) as ArrayRef)]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let ivf = IvfBuildParams::try_with_centroids(1, Arc::new(vectors(&[0.0]))).unwrap();
    // Two sub-vectors. The first has a codeword for each known residual;
    // the second contains only zeros, as do the last four vector coordinates.
    let mut codebook = vec![0.0; 256 * DIM];
    for (code, residual) in codebook[..256 * (DIM / 2)].chunks_mut(DIM / 2).enumerate() {
        let x = X[code % X.len()];
        residual[0] = x;
        residual[1] = (1.0 - x * x).sqrt() - 1.0;
    }
    let pq = PQBuildParams::with_codebook(2, 8, Arc::new(Float32Array::from(codebook)));
    let metric = MetricType::Cosine;
    let hnsw = HnswBuildParams::default();
    let sq = SQBuildParams::default();
    let mut params = match index_type {
        IndexType::IvfPq => VectorIndexParams::with_ivf_pq_params(metric, ivf, pq),
        IndexType::IvfSq => VectorIndexParams::with_ivf_sq_params(metric, ivf, sq),
        IndexType::IvfHnswPq => VectorIndexParams::with_ivf_hnsw_pq_params(metric, ivf, hnsw, pq),
        IndexType::IvfHnswSq => VectorIndexParams::with_ivf_hnsw_sq_params(metric, ivf, hnsw, sq),
        _ => unreachable!(),
    };
    if matches!(metadata, CosineIndexMetadata::Legacy) {
        params.version(IndexFileVersion::Legacy);
    }
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();
    if !matches!(metadata, CosineIndexMetadata::Matching) {
        let original = dataset.load_indices_by_name("idx").await.unwrap().remove(0);
        let index_details = matches!(metadata, CosineIndexMetadata::DeclaredFlat).then(|| {
            Arc::new(crate::index::vector::details::vector_index_details(
                &VectorIndexParams::ivf_flat(1, MetricType::Cosine),
                Some(X.len()),
            ))
        });
        let modified = lance_table::format::IndexMetadata {
            index_details,
            ..original.clone()
        };
        dataset = Dataset::commit(
            WriteDestination::Dataset(Arc::new(dataset.clone())),
            Operation::CreateIndex {
                new_indices: vec![modified],
                removed_indices: vec![original],
            },
            Some(dataset.version().version),
            None,
            None,
            Default::default(),
            false,
        )
        .await
        .unwrap();
    }

    let keys = vectors(&[1.0, 1.0]);
    let key = keys.value(0);
    let scan = |dataset: &Dataset, query: &dyn Array, k, lower, upper| {
        let mut scan = dataset.scan();
        scan.nearest("vec", query, k)
            .unwrap()
            .distance_metric(metric)
            .nprobes(1)
            .ef(64)
            .approx_mode(ApproxMode::Accurate)
            .distance_range(lower, upper)
            .with_row_id()
            .project::<&str>(&[])
            .unwrap();
        scan
    };
    let scores = |batch: &RecordBatch| {
        batch[ROW_ID]
            .as_primitive::<arrow::datatypes::UInt64Type>()
            .values()
            .iter()
            .copied()
            .zip(
                batch[DIST_COL]
                    .as_primitive::<Float32Type>()
                    .values()
                    .iter()
                    .copied(),
            )
            .collect::<Vec<_>>()
    };

    let all = scan(&dataset, key.as_ref(), X.len(), None, None);
    let plan = all.create_plan().await.unwrap();
    let mut raw_topk = None;
    assert!(
        plan.exists(|node| {
            let is_raw_topk = node
                .downcast_ref::<SortExec>()
                .is_some_and(|sort| sort.input().is::<ANNIvfSubIndexExec>());
            if is_raw_topk {
                raw_topk = Some(node.clone());
            }
            Ok(is_raw_topk)
        })
        .unwrap(),
        "{}",
        displayable(plan.as_ref()).indent(false)
    );
    let raw_topk = raw_topk.unwrap();
    let raw_schema = raw_topk.schema();
    let raw_batches = execute_plan(raw_topk, all.execution_options())
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let raw = scores(&arrow::compute::concat_batches(&raw_schema, &raw_batches).unwrap());
    let public = scores(&all.try_into_batch().await.unwrap());
    assert_eq!(raw.len(), X.len());
    assert_eq!(
        public,
        raw.iter().map(|&(id, d)| (id, d * 0.5)).collect::<Vec<_>>()
    );
    for &(id, distance) in &public {
        assert!(
            (distance - (1.0 - X[id as usize])).abs() < 0.015,
            "{public:?}"
        );
    }

    // Use actual scores for exact endpoint membership. The first eight
    // indexed candidates are too close; a post-top-k filter would lose the page.
    let (lower, upper) = (public[8].1, public[11].1);
    let bounded = scan(&dataset, key.as_ref(), 4, Some(lower), Some(upper))
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(scores(&bounded), public[8..11]);

    let batch = scan(&dataset, &keys, 3, Some(0.30), Some(0.50));
    assert_eq!(
        batch
            .explain_plan(false)
            .await
            .unwrap()
            .contains("ANNIvfBatch"),
        matches!(index_type, IndexType::IvfPq | IndexType::IvfSq)
            && !matches!(metadata, CosineIndexMetadata::Legacy)
    );
    let batch = batch.try_into_batch().await.unwrap();
    for query_index in 0..2 {
        let hits = scores(&rows_for_query(&batch, query_index));
        assert_eq!(
            hits.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            [8, 9, 10]
        );
        for (id, distance) in hits {
            assert!((distance - (1.0 - X[id as usize])).abs() < 0.015);
        }
    }
    let exact = scan(&dataset, key.as_ref(), 3, Some(0.30), Some(0.50))
        .refine(2)
        .try_into_batch()
        .await
        .unwrap();
    let hits = scores(&exact);
    assert_eq!(
        hits.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
        [8, 9, 10]
    );
    for (id, distance) in hits {
        assert!((distance - (1.0 - X[id as usize])).abs() < 1e-6);
    }

    let fresh_id = if index_type == IndexType::IvfSq {
        let fragment = dataset.get_fragment(0).unwrap();
        let field_id = dataset.schema().field_id("vec").unwrap();
        let mut writer = fragment
            .write_overlay(&dataset.schema().project_by_ids(&[field_id], true))
            .await
            .unwrap();
        writer
            .write_batch(
                &RecordBatch::try_from_iter([
                    (ROW_ADDR, Arc::new(UInt64Array::from(vec![12])) as ArrayRef),
                    ("vec", Arc::new(vectors(&[0.65]))),
                ])
                .unwrap(),
            )
            .await
            .unwrap();
        let group = writer.finish().await.unwrap().unwrap();
        dataset = Dataset::commit(
            WriteDestination::Dataset(Arc::new(dataset.clone())),
            Operation::DataOverlay {
                groups: vec![group],
            },
            Some(dataset.version().version),
            None,
            None,
            Default::default(),
            false,
        )
        .await
        .unwrap();
        12_u64
    } else {
        let appended =
            RecordBatch::try_from_iter([("vec", Arc::new(vectors(&[0.65])) as ArrayRef)]).unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(appended.clone())], appended.schema()),
                None,
            )
            .await
            .unwrap();
        lance_core::utils::address::RowAddress::new_from_parts(
            dataset.get_fragments().last().unwrap().id() as u32,
            0,
        )
        .into()
    };
    let mixed_scan = scan(&dataset, key.as_ref(), 3, Some(0.30), Some(0.50));
    let check_mixed = |batch: &RecordBatch, tolerance| {
        let hits = scores(batch);
        assert_eq!(
            hits.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            [8, fresh_id, 9]
        );
        for ((_, distance), expected) in hits.into_iter().zip([0.33_f32, 0.35, 0.37]) {
            assert!((distance - expected).abs() < tolerance);
        }
    };
    check_mixed(&mixed_scan.try_into_batch().await.unwrap(), 1e-6);
    let mixed_batch = scan(&dataset, &keys, 3, Some(0.30), Some(0.50));
    let plan = mixed_batch.explain_plan(false).await.unwrap();
    assert_eq!(
        plan.contains("ANNIvfBatch"),
        index_type == IndexType::IvfPq && !matches!(metadata, CosineIndexMetadata::Legacy),
        "{plan}"
    );
    let results = mixed_batch.try_into_batch().await.unwrap();
    for i in 0..keys.len() {
        check_mixed(&rows_for_query(&results, i), 1e-6);
    }
    if index_type == IndexType::IvfSq {
        let quantized = scan(&dataset, key.as_ref(), 3, Some(0.30), Some(0.50))
            .quantized_refine(2)
            .try_into_batch()
            .await
            .unwrap();
        check_mixed(&quantized, 0.015);
    }
}

#[tokio::test]
async fn test_ivf_rq_adaptive_range_and_unindexed_tail() {
    const DIM: usize = 32;
    fn vectors(angles: impl IntoIterator<Item = f32>) -> FixedSizeListArray {
        let values = angles.into_iter().flat_map(|angle| {
            let mut vector = [0.0; DIM];
            (vector[1], vector[0]) = angle.sin_cos();
            vector
        });
        FixedSizeListArray::try_new_from_values(Float32Array::from_iter_values(values), DIM as i32)
            .unwrap()
    }

    fn batch(ids: Vec<i32>, angles: impl IntoIterator<Item = f32>) -> RecordBatch {
        use arrow_array::{ArrayRef, Int32Array};
        RecordBatch::try_from_iter([
            ("i", Arc::new(Int32Array::from(ids)) as ArrayRef),
            ("vec", Arc::new(vectors(angles))),
        ])
        .unwrap()
    }

    fn scores(batch: &RecordBatch) -> Vec<(i32, f32)> {
        batch["i"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .zip(
                batch[DIST_COL]
                    .as_primitive::<Float32Type>()
                    .values()
                    .iter()
                    .copied(),
            )
            .collect()
    }

    let rows = batch(
        (0..64).collect(),
        [0.2, 0.9, 1.4, 0.03]
            .into_iter()
            .chain((4..64).map(|i| if i % 2 == 0 { 0.3 } else { 1.1 })),
    );
    let mut dataset = Dataset::write(
        arrow_array::RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut ivf = IvfBuildParams::new(2);
    ivf.centroids = Some(Arc::new(vectors([0.0, 1.5])));
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("ivf_rq".into()),
            &VectorIndexParams::with_ivf_rq_params(
                MetricType::Cosine,
                ivf,
                RQBuildParams::with_rotation_type(8, RQRotationType::Fast),
            ),
            true,
        )
        .await
        .unwrap();
    let query = vectors([0.0]).value(0);
    let scanner = |dataset: &Dataset, k, filter| {
        let mut scan = dataset.scan();
        configure_adaptive_scan(&mut scan, query.as_ref(), k, Some(filter), Some(2), true);
        scan.search_effort(0.0).unwrap();
        scan.approx_mode(ApproxMode::Accurate);
        scan
    };

    let mut exhaustive = scanner(&dataset, 4, "i < 4");
    exhaustive.minimum_nprobes(2).fast_search();
    let exhaustive = scores(&exhaustive.try_into_batch().await.unwrap());
    assert_eq!(
        exhaustive.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
        [3, 0, 1, 2]
    );

    let mut initial_only = scanner(&dataset, 4, "i < 4");
    initial_only.maximum_nprobes(1).fast_search();
    let initial_only = scores(&initial_only.try_into_batch().await.unwrap());
    assert_eq!(
        initial_only.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
        [3, 0]
    );

    // Use bounds with slack because the initial and late scoring paths need
    // not produce bit-identical distances.
    let mut ranged = scanner(&dataset, 4, "i < 4");
    ranged.distance_range(Some(0.01), Some(0.60)).fast_search();
    let ranged = scores(&ranged.try_into_batch().await.unwrap());
    assert_eq!(ranged.iter().map(|&(id, _)| id).collect::<Vec<_>>(), [0, 1]);
    assert!(
        ranged
            .iter()
            .all(|&(_, score)| (0.01..0.60).contains(&score))
    );

    // Check equality at both range edges using the same fixed scorer.
    let edge_score = initial_only[1].1;
    for (lower, upper, expected) in [
        (Some(edge_score), None, initial_only[1]),
        (None, Some(edge_score), initial_only[0]),
    ] {
        let mut edge = scanner(&dataset, 4, "i < 4");
        edge.maximum_nprobes(1)
            .distance_range(lower, upper)
            .fast_search();
        assert_eq!(scores(&edge.try_into_batch().await.unwrap()), [expected]);
    }

    let tail = batch(vec![64, 65], [0.0, 0.01]);
    dataset
        .append(
            arrow_array::RecordBatchIterator::new([Ok(tail.clone())], tail.schema()),
            None,
        )
        .await
        .unwrap();
    dataset.delete("i = 64").await.unwrap();
    let filter = "i = 0 OR i >= 64";
    let mut indexed_only = scanner(&dataset, 1, filter);
    indexed_only.fast_search();
    let indexed_only = scores(&indexed_only.try_into_batch().await.unwrap());
    assert_eq!(indexed_only.len(), 1);
    assert_eq!(indexed_only[0].0, 0);
    assert!((indexed_only[0].1 - (1.0 - 0.2_f32.cos())).abs() < 1e-3);

    let complete = scores(&scanner(&dataset, 1, filter).try_into_batch().await.unwrap());
    assert_eq!(complete.len(), 1);
    assert_eq!(complete[0].0, 65);
    assert!((complete[0].1 - (1.0 - 0.01_f32.cos())).abs() < 1e-6);

    // Both keys need late probes, but must share the appended scan even
    // when adaptive RQ and exact overfetch require scalar ANN searches.
    let keys = vectors([0.0, 1.5]);
    let mixed = |key: &dyn Array| {
        let mut scan = dataset.scan();
        configure_adaptive_scan(&mut scan, key, 4, Some("i < 4 OR i >= 64"), Some(2), true);
        scan.search_effort(0.0).unwrap().refine(2);
        scan
    };
    let scan = mixed(&keys);
    let plan = scan.explain_plan(false).await.unwrap();
    assert_eq!(plan.matches("LanceScan:").count(), 1, "{plan}");
    let results = scan.try_into_batch().await.unwrap();
    for i in 0..keys.len() {
        let single = mixed(keys.value(i).as_ref())
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(single.num_rows(), 4);
        assert_eq!(scores(&rows_for_query(&results, i)), scores(&single));
    }
}

/// Batch search with adaptive nprobes must return exactly what each query
/// returns on its own: same initial budget, same late-search stop point, and
/// the same "fewer than k rows match" shortcut. RQ preserves this through
/// the per-query fallback until its batch scorer has matching semantics.
#[rstest]
#[tokio::test]
async fn test_batch_knn_adaptive_nprobes_matches_single(
    #[values("IVF_FLAT", "IVF_PQ", "IVF_SQ", "IVF_RQ")] index_type: &str,
) {
    let dataset = adaptive_batch_dataset(index_type, false, MetricType::L2).await;
    let query_values = adaptive_batch_queries(&dataset).await;
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    let k = 10;

    for (filter, maximum_nprobes) in [
        (None, None),                   // No filter.
        (Some("i % 97 = 0"), None),     // Late search.
        (Some("i % 97 = 0"), Some(3)),  // Late search, capped.
        (Some("i % 97 = 0"), Some(99)), // The maximum exceeds the partition count.
        (Some("i < 5"), None),          // Fewer than k rows match.
        (Some("i < 0"), None),          // No matches.
    ] {
        let context = format!("{index_type} {filter:?} max={maximum_nprobes:?}");
        let mut scan = dataset.scan();
        configure_adaptive_scan(&mut scan, &queries, k, filter, maximum_nprobes, true);
        let plan = scan.explain_plan(false).await.unwrap();
        assert_eq!(
            plan.contains("ANNIvfBatch"),
            index_type != "IVF_RQ",
            "{context}: adaptive RQ must preserve the per-query path; other types share scans:\n{plan}"
        );
        let batch = scan.try_into_batch().await.unwrap();

        let mut hits = 0;
        let mut expected_total = 0;
        for query_index in 0..ADAPTIVE_QUERIES {
            let query = Float32Array::from(
                query_values[query_index * ADAPTIVE_DIM..(query_index + 1) * ADAPTIVE_DIM].to_vec(),
            );
            let mut single_scan = dataset.scan();
            configure_adaptive_scan(&mut single_scan, &query, k, filter, maximum_nprobes, true);
            let single = single_scan.try_into_batch().await.unwrap();
            let batch_rows = rows_for_query(&batch, query_index);
            assert_eq!(
                batch_rows["i"].as_primitive::<Int32Type>().values(),
                single["i"].as_primitive::<Int32Type>().values(),
                "{context} query {query_index}: batch rows must match single-query rows"
            );
            assert_eq!(
                batch_rows[DIST_COL].as_primitive::<Float32Type>().values(),
                single[DIST_COL].as_primitive::<Float32Type>().values(),
                "{context} query {query_index}: batch distances must match single-query"
            );

            let mut flat_scan = dataset.scan();
            configure_adaptive_scan(&mut flat_scan, &query, k, filter, None, false);
            let flat = flat_scan.try_into_batch().await.unwrap();
            let expected: HashSet<i32> = flat["i"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .collect();
            expected_total += expected.len();
            hits += batch_rows["i"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .filter(|i| expected.contains(i))
                .count();
        }
        // Capping maximum_nprobes limits recall by design; the equality above
        // is what matters there.
        if maximum_nprobes.is_none() && expected_total > 0 {
            let recall = hits as f32 / expected_total as f32;
            assert!(
                recall >= 0.5,
                "{index_type} {filter:?}: recall {recall} below 0.5"
            );
        }
        if filter == Some("i < 0") {
            assert_eq!(batch.num_rows(), 0, "{context}");
        } else if filter == Some("i < 5") {
            // Only 5 rows can match, and the shortcut returns all of them.
            assert_eq!(batch.num_rows(), ADAPTIVE_QUERIES * 5, "{context}");
        } else if maximum_nprobes.is_none() {
            // Late search keeps probing until every query has k rows.
            assert_eq!(batch.num_rows(), ADAPTIVE_QUERIES * k, "{context}");
        }
        if index_type == "IVF_RQ" {
            let mut fixed_scan = dataset.scan();
            configure_adaptive_scan(&mut fixed_scan, &queries, k, filter, None, true);
            // The explicit minimum above takes precedence over `nprobes`, so pin
            // equal bounds to select fixed probing.
            fixed_scan.minimum_nprobes(16).maximum_nprobes(16);
            assert!(
                fixed_scan
                    .explain_plan(false)
                    .await
                    .unwrap()
                    .contains("ANNIvfBatch"),
                "{filter:?}: fixed-probe RQ must retain its existing shared-scan path"
            );
            let fixed = fixed_scan.try_into_batch().await.unwrap();
            let rows_per_query = match filter {
                Some("i < 0") => 0,
                Some("i < 5") => 5,
                _ => k,
            };
            assert_eq!(
                fixed.num_rows(),
                ADAPTIVE_QUERIES * rows_per_query,
                "{filter:?}: fixed-probe RQ row count"
            );
        }
    }
}

/// A filter that passes few rows spreads the nearest matches over more
/// partitions than an unfiltered search of the same `k` reads. Recall is relative
/// to searching every partition of the same index, so it measures the choice of
/// partitions alone.
#[rstest]
#[tokio::test]
async fn test_adaptive_nprobes_selective_filter_recall(
    #[values("IVF_FLAT", "IVF_PQ", "IVF_SQ", "IVF_RQ")] index_type: &str,
    #[values(false, true)] is_multi_delta: bool,
) {
    let num_partitions = 64;
    let k = 10;
    let filter = Some("i % 50 = 0");
    let dataset = adaptive_dataset(
        index_type,
        is_multi_delta,
        MetricType::L2,
        4_000,
        num_partitions,
    )
    .await;
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(adaptive_batch_queries(&dataset).await),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();

    let mut scan = dataset.scan();
    configure_adaptive_scan(&mut scan, &queries, k, filter, None, true);
    let batch = scan.try_into_batch().await.unwrap();
    let mut exhaustive_scan = dataset.scan();
    configure_adaptive_scan(&mut exhaustive_scan, &queries, k, filter, None, true);
    exhaustive_scan
        .minimum_nprobes(num_partitions)
        .maximum_nprobes(num_partitions);
    let exhaustive = exhaustive_scan.try_into_batch().await.unwrap();

    let mut single_hits = 0;
    let mut batch_hits = 0;
    for query_index in 0..ADAPTIVE_QUERIES {
        let nearest = rows_for_query(&exhaustive, query_index);
        let nearest = nearest["i"].as_primitive::<Int32Type>().values();
        assert_eq!(nearest.len(), k);
        let count_hits = |found: &RecordBatch| {
            let found = found["i"].as_primitive::<Int32Type>().values();
            nearest.iter().filter(|id| found.contains(id)).count()
        };
        let query = queries.value(query_index);
        let mut single_scan = dataset.scan();
        configure_adaptive_scan(&mut single_scan, &query, k, filter, None, true);
        single_hits += count_hits(&single_scan.try_into_batch().await.unwrap());
        batch_hits += count_hits(&rows_for_query(&batch, query_index));
    }
    for (search, hits) in [("single", single_hits), ("batch", batch_hits)] {
        let recall = hits as f32 / (ADAPTIVE_QUERIES * k) as f32;
        assert!(recall >= 0.7, "{search} recall {recall} below 0.7");
    }
}

#[tokio::test]
async fn test_rq_batch_probe_routing_with_filtered_deletions() {
    let mut dataset = adaptive_batch_dataset("IVF_RQ", false, MetricType::L2).await;
    let values = adaptive_batch_queries(&dataset).await;
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(values[..2 * ADAPTIVE_DIM].to_vec()),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    dataset.delete("i = 3").await.unwrap();

    for minimum in [1, 16] {
        let mut scan = dataset.scan();
        configure_adaptive_scan(&mut scan, &queries, 10, Some("i < 8"), Some(16), true);
        scan.minimum_nprobes(minimum).query_parallelism(1).refine(1);
        let plan = scan.explain_plan(false).await.unwrap();
        let fixed = minimum == 16;
        assert_eq!(plan.contains("ANNIvfBatch"), fixed, "{plan}");
        assert_eq!(plan.contains("ANNSubIndex"), !fixed, "{plan}");

        let batch = scan.try_into_batch().await.unwrap();
        assert_eq!(batch.num_rows(), 14);
        for query_index in 0..2 {
            let rows = rows_for_query(&batch, query_index);
            let mut ids = rows["i"].as_primitive::<Int32Type>().values().to_vec();
            ids.sort_unstable();
            assert_eq!(ids, [0, 1, 2, 4, 5, 6, 7]);
        }
    }
}

/// Distance ranges are applied while scoring each partition, so with adaptive
/// probing a narrow range leaves queries short of `k` rows and sends them into
/// late search. The shared node must still return the single-query rows.
#[rstest]
#[tokio::test]
async fn test_batch_knn_adaptive_distance_range_matches_single(
    #[values("IVF_FLAT", "IVF_PQ")] index_type: &str,
) {
    let dataset = adaptive_batch_dataset(index_type, false, MetricType::L2).await;
    let query_values = adaptive_batch_queries(&dataset).await;
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    let k = 10;
    for (range, filter) in itertools::iproduct!(
        [
            (Some(0.1), Some(0.5)),
            (Some(0.3), Some(0.4)),
            (None, Some(0.2))
        ],
        [None, Some("i % 7 = 0")]
    ) {
        let (lower, upper) = range;

        let mut scan = dataset.scan();
        configure_adaptive_scan(&mut scan, &queries, k, filter, None, true);
        scan.distance_range(lower, upper);
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ANNIvfBatch"),
            "{index_type} {range:?} {filter:?}: got:\n{plan}"
        );
        let batch = scan.try_into_batch().await.unwrap();
        // A range that excluded every row would make the comparison vacuous.
        assert!(batch.num_rows() > 0, "{index_type} {range:?} {filter:?}");

        for query_index in 0..ADAPTIVE_QUERIES {
            let query = Float32Array::from(
                query_values[query_index * ADAPTIVE_DIM..(query_index + 1) * ADAPTIVE_DIM].to_vec(),
            );
            let mut single_scan = dataset.scan();
            configure_adaptive_scan(&mut single_scan, &query, k, filter, None, true);
            single_scan.distance_range(lower, upper);
            let single = single_scan.try_into_batch().await.unwrap();
            let batch_rows = rows_for_query(&batch, query_index);
            assert_eq!(
                batch_rows["i"].as_primitive::<Int32Type>().values(),
                single["i"].as_primitive::<Int32Type>().values(),
                "{index_type} {range:?} {filter:?} query {query_index}: rows must match single-query"
            );
            assert_eq!(
                batch_rows[DIST_COL].as_primitive::<Float32Type>().values(),
                single[DIST_COL].as_primitive::<Float32Type>().values(),
                "{index_type} {range:?} {filter:?} query {query_index}: distances must match"
            );
        }
    }
}

/// When the prefilter allows `k` rows or fewer, late search can return the
/// allowed rows it has not reached instead of probing further. It does not apply
/// a distance range to them, so a query with a range must probe for them instead.
#[tokio::test]
async fn test_knn_adaptive_fewer_than_k_match_keeps_distance_range() {
    let dataset = adaptive_batch_dataset("IVF_FLAT", false, MetricType::L2).await;
    let query_values = adaptive_batch_queries(&dataset).await;
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    let k = 10;
    // Only 5 rows match, fewer than k.
    let filter = Some("i < 5");

    for ((lower, upper), is_batch) in
        itertools::iproduct!([(None, Some(0.01)), (Some(0.5), None)], [false, true])
    {
        let batch = if is_batch {
            let mut scan = dataset.scan();
            configure_adaptive_scan(&mut scan, &queries, k, filter, None, true);
            scan.distance_range(lower, upper);
            Some(scan.try_into_batch().await.unwrap())
        } else {
            None
        };

        for query_index in 0..ADAPTIVE_QUERIES {
            let query = Float32Array::from(
                query_values[query_index * ADAPTIVE_DIM..(query_index + 1) * ADAPTIVE_DIM].to_vec(),
            );
            let indexed = match &batch {
                Some(batch) => rows_for_query(batch, query_index),
                None => {
                    let mut scan = dataset.scan();
                    configure_adaptive_scan(&mut scan, &query, k, filter, None, true);
                    scan.distance_range(lower, upper);
                    scan.try_into_batch().await.unwrap()
                }
            };
            let mut flat_scan = dataset.scan();
            configure_adaptive_scan(&mut flat_scan, &query, k, filter, None, false);
            flat_scan.distance_range(lower, upper);
            let flat = flat_scan.try_into_batch().await.unwrap();

            let rows = |batch: &RecordBatch| {
                let mut rows = batch["i"].as_primitive::<Int32Type>().values().to_vec();
                rows.sort_unstable();
                rows
            };
            assert_eq!(
                rows(&indexed),
                rows(&flat),
                "{lower:?}..{upper:?} batch={is_batch} query {query_index}: \
                 indexed rows must match a flat search, got distances {:?}",
                indexed[DIST_COL].as_primitive::<Float32Type>().values()
            );
            for distance in indexed[DIST_COL].as_primitive::<Float32Type>().values() {
                assert!(
                    lower.is_none_or(|lower| *distance >= lower)
                        && upper.is_none_or(|upper| *distance < upper),
                    "{lower:?}..{upper:?} batch={is_batch} query {query_index}: \
                     distance {distance} is outside the range"
                );
            }
        }
    }
}

/// When the prefilter allows `k` rows or fewer, late search returns the allowed
/// rows it has not reached without probing for them. It must give each the
/// distance a flat search does, on the scale of the index's own distances.
async fn check_unprobed_rows_are_scored(
    dataset: &Dataset,
    queries: &FixedSizeListArray,
    metric: MetricType,
) {
    let k = 10;
    // One row in 500: matches in every fragment, fewer than k in total.
    let filter = Some("i % 500 = 3");
    let scan = |query: &dyn Array, maximum_nprobes, use_index| {
        let mut scan = dataset.scan();
        configure_adaptive_scan(&mut scan, query, k, filter, maximum_nprobes, use_index);
        scan.distance_metric(metric);
        scan
    };
    // Late search starts after the nearest partition of each segment.
    let late_search = async |query: &dyn Array| {
        let mut scan = scan(query, None, true);
        scan.search_effort(0.0).unwrap();
        scan.try_into_batch().await.unwrap()
    };
    let distances_by_row = |batch: &RecordBatch| {
        let distances = batch[DIST_COL].as_primitive::<Float32Type>().values();
        assert!(distances.is_sorted(), "rows out of order: {distances:?}");
        let rows = batch["i"].as_primitive::<Int32Type>().values();
        let by_row: HashMap<_, _> = rows
            .iter()
            .copied()
            .zip(distances.iter().copied())
            .collect();
        assert_eq!(by_row.len(), rows.len(), "a row came back twice: {rows:?}");
        by_row
    };

    let batch = late_search(queries).await;
    let mut num_unprobed = 0;
    for query_index in 0..queries.len() {
        let query = queries.value(query_index);
        let flat = scan(&query, None, false).try_into_batch().await.unwrap();
        let mut expected = distances_by_row(&flat);
        let probed = scan(&query, Some(1), true).try_into_batch().await.unwrap();
        let probed = distances_by_row(&probed);
        num_unprobed += expected.len() - probed.len();
        // A probed row keeps the distance the index gives it.
        expected.extend(probed);

        let single = late_search(&query).await;
        let batch_rows = rows_for_query(&batch, query_index);
        for (search, found) in [("single", &single), ("batch", &batch_rows)] {
            let found = distances_by_row(found);
            assert_eq!(found.len(), expected.len(), "{search} query {query_index}");
            for (row, expected) in &expected {
                approx::assert_relative_eq!(found[row], *expected, max_relative = 1e-3);
            }
        }
    }
    assert!(
        num_unprobed > 0,
        "every matching row was in a probed partition"
    );
}

#[rstest]
#[case::flat_l2("IVF_FLAT", MetricType::L2, false)]
#[case::flat_cosine("IVF_FLAT", MetricType::Cosine, true)]
#[case::flat_dot("IVF_FLAT", MetricType::Dot, false)]
#[case::pq_l2("IVF_PQ", MetricType::L2, true)]
#[case::pq_cosine("IVF_PQ", MetricType::Cosine, false)]
#[case::pq_dot("IVF_PQ", MetricType::Dot, false)]
#[case::sq_cosine("IVF_SQ", MetricType::Cosine, true)]
#[case::rq_cosine("IVF_RQ", MetricType::Cosine, false)]
#[case::rq_dot("IVF_RQ", MetricType::Dot, true)]
#[tokio::test]
async fn test_knn_adaptive_fewer_than_k_match_scores_unprobed_rows(
    #[case] index_type: &str,
    #[case] metric: MetricType,
    #[case] is_multi_delta: bool,
) {
    let dataset = adaptive_batch_dataset(index_type, is_multi_delta, metric).await;
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(adaptive_batch_queries(&dataset).await),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    check_unprobed_rows_are_scored(&dataset, &queries, metric).await;
}

/// An index over `Int8` vectors is searched with a `Float32` query.
#[rstest]
#[case::int8_pq(
    DataType::Int8,
    VectorIndexParams::ivf_pq(16, 8, 4, MetricType::L2, 10)
)]
#[case::int8_rq(DataType::Int8, VectorIndexParams::ivf_rq(16, 8, MetricType::Dot))]
#[case::float16_flat(DataType::Float16, VectorIndexParams::ivf_flat(16, MetricType::L2))]
#[case::float64_flat(DataType::Float64, VectorIndexParams::ivf_flat(16, MetricType::L2))]
#[tokio::test]
async fn test_knn_adaptive_fewer_than_k_match_scores_unprobed_element_types(
    #[case] element_type: DataType,
    #[case] params: VectorIndexParams,
) {
    let vector_type = DataType::FixedSizeList(
        Arc::new(ArrowField::new("item", element_type, true)),
        ADAPTIVE_DIM as i32,
    );
    let vectors = |num_vectors: usize, shift: usize| {
        let values = (0..num_vectors * ADAPTIVE_DIM)
            .map(|i| ((i + shift) * 7919 % 251) as f32 - 125.0)
            .collect::<Vec<_>>();
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from(values),
            ADAPTIVE_DIM as i32,
        )
        .unwrap();
        arrow_cast::cast(&vectors, &vector_type).unwrap()
    };
    let rows = RecordBatch::try_from_iter([
        (
            "i",
            Arc::new(Int32Array::from_iter_values(0..2000)) as ArrayRef,
        ),
        ("vec", vectors(2000, 0)),
    ])
    .unwrap();
    let schema = rows.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(rows)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();
    let queries = vectors(ADAPTIVE_QUERIES, 3);
    check_unprobed_rows_are_scored(&dataset, queries.as_fixed_size_list(), params.metric_type)
        .await;
}

/// A row with a null vector has no index entry, so probing never reaches it.
/// When the prefilter allows `k` rows or fewer, late search returns the allowed
/// rows it has not reached without probing for them; it must leave out
/// those without a vector, as a flat search does.
#[rstest]
#[tokio::test]
async fn test_knn_adaptive_fewer_than_k_match_skips_null_vectors(
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    let num_rows = 2000;
    let null_rows = [1, 3];
    let values = array::rand::<Float32Type>()
        .generate_default(RowCount::from((num_rows * ADAPTIVE_DIM) as u64))
        .unwrap();
    let validity = (0..num_rows)
        .map(|i| !null_rows.contains(&i))
        .collect::<Vec<_>>();
    let vectors = FixedSizeListArray::try_new(
        Arc::new(arrow_schema::Field::new(
            "item",
            arrow_schema::DataType::Float32,
            true,
        )),
        ADAPTIVE_DIM as i32,
        values,
        Some(validity.into()),
    )
    .unwrap();
    let rows = RecordBatch::try_from_iter([
        (
            "i",
            Arc::new(arrow_array::Int32Array::from_iter_values(
                0..num_rows as i32,
            )) as arrow_array::ArrayRef,
        ),
        ("vec", Arc::new(vectors)),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        arrow_array::RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 500,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("idx".into()),
            &VectorIndexParams::ivf_flat(16, MetricType::L2),
            true,
        )
        .await
        .unwrap();

    let query_values = (0..ADAPTIVE_QUERIES * ADAPTIVE_DIM)
        .map(|i| (i % 7) as f32 / 7.0)
        .collect::<Vec<_>>();
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    let k = 10;
    // Rows 0..5 match, fewer than k, and two of them have no vector.
    let filter = Some("i < 5");

    for is_batch in [false, true] {
        let batch = if is_batch {
            let mut scan = dataset.scan();
            configure_adaptive_scan(&mut scan, &queries, k, filter, None, true);
            Some(scan.try_into_batch().await.unwrap())
        } else {
            None
        };
        for query_index in 0..ADAPTIVE_QUERIES {
            let indexed = match &batch {
                Some(batch) => rows_for_query(batch, query_index),
                None => {
                    let query = Float32Array::from(
                        query_values[query_index * ADAPTIVE_DIM..(query_index + 1) * ADAPTIVE_DIM]
                            .to_vec(),
                    );
                    let mut scan = dataset.scan();
                    configure_adaptive_scan(&mut scan, &query, k, filter, None, true);
                    scan.try_into_batch().await.unwrap()
                }
            };
            let mut rows = indexed["i"].as_primitive::<Int32Type>().values().to_vec();
            rows.sort_unstable();
            assert_eq!(
                rows,
                vec![0, 2, 4],
                "batch={is_batch} query {query_index}: rows without a vector must not be \
                 returned, got distances {:?}",
                indexed[DIST_COL].as_primitive::<Float32Type>().values()
            );
        }
    }
}

/// An index build also leaves out a row whose vector it cannot score: one with
/// a `NaN` element, or an all-zero vector under cosine, which has no
/// direction. Probing never reaches such a row either, so the fewer-than-k
/// shortcut must leave it out, as a flat search does. A cosine build keeps a
/// nonzero vector with a null element (normalizing reads it as zero, as flat
/// search does), so the shortcut must keep that row.
#[rstest]
#[tokio::test]
async fn test_knn_adaptive_fewer_than_k_match_skips_unindexable_vectors(
    #[values(MetricType::Cosine, MetricType::L2)] metric: MetricType,
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    let num_rows = 2000;
    let unindexable_rows = [1, 3];
    let mut values = array::rand::<Float32Type>()
        .generate_default(RowCount::from((num_rows * ADAPTIVE_DIM) as u64))
        .unwrap()
        .as_primitive::<Float32Type>()
        .values()
        .to_vec();
    for row in unindexable_rows {
        let vector = &mut values[row * ADAPTIVE_DIM..(row + 1) * ADAPTIVE_DIM];
        if metric == MetricType::Cosine {
            vector.fill(0.0);
        } else {
            vector[0] = f32::NAN;
        }
    }
    // Under cosine, row 2 has a null first element and stays indexable.
    let null_element = (metric == MetricType::Cosine).then_some(2 * ADAPTIVE_DIM);
    let values = Float32Array::from_iter(
        values
            .iter()
            .enumerate()
            .map(|(i, value)| (Some(i) != null_element).then_some(*value)),
    );
    let vectors = FixedSizeListArray::try_new_from_values(values, ADAPTIVE_DIM as i32).unwrap();
    let rows = RecordBatch::try_from_iter([
        (
            "i",
            Arc::new(arrow_array::Int32Array::from_iter_values(
                0..num_rows as i32,
            )) as arrow_array::ArrayRef,
        ),
        ("vec", Arc::new(vectors)),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        arrow_array::RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 500,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("idx".into()),
            &VectorIndexParams::ivf_flat(16, metric),
            true,
        )
        .await
        .unwrap();

    let query_values = (0..ADAPTIVE_QUERIES * ADAPTIVE_DIM)
        .map(|i| (i % 7) as f32 / 7.0 + 0.1)
        .collect::<Vec<_>>();
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    let k = 10;
    // Rows 0..5 match, fewer than k, and two of them cannot be indexed.
    let filter = Some("i < 5");

    for is_batch in [false, true] {
        let batch = if is_batch {
            let mut scan = dataset.scan();
            configure_adaptive_scan(&mut scan, &queries, k, filter, None, true);
            scan.distance_metric(metric);
            Some(scan.try_into_batch().await.unwrap())
        } else {
            None
        };
        for query_index in 0..ADAPTIVE_QUERIES {
            let query = Float32Array::from(
                query_values[query_index * ADAPTIVE_DIM..(query_index + 1) * ADAPTIVE_DIM].to_vec(),
            );
            let indexed = match &batch {
                Some(batch) => rows_for_query(batch, query_index),
                None => {
                    let mut scan = dataset.scan();
                    configure_adaptive_scan(&mut scan, &query, k, filter, None, true);
                    scan.distance_metric(metric);
                    scan.try_into_batch().await.unwrap()
                }
            };
            let mut flat_scan = dataset.scan();
            configure_adaptive_scan(&mut flat_scan, &query, k, filter, None, false);
            flat_scan.distance_metric(metric);
            let flat = flat_scan.try_into_batch().await.unwrap();
            let mut flat_rows = flat["i"].as_primitive::<Int32Type>().values().to_vec();
            flat_rows.sort_unstable();
            assert_eq!(flat_rows, vec![0, 2, 4], "flat search, {metric:?}");

            let mut rows = indexed["i"].as_primitive::<Int32Type>().values().to_vec();
            rows.sort_unstable();
            assert_eq!(
                rows,
                flat_rows,
                "{metric:?} batch={is_batch} query {query_index}: rows the index left out \
                 must not be returned, got distances {:?}",
                indexed[DIST_COL].as_primitive::<Float32Type>().values()
            );
        }
    }
}

/// `search_effort` scales each query's initial budget inside
/// `AutoProbePolicy`, so the shared-scan batch node must return what
/// single-query search returns at every effort level.
#[rstest]
#[tokio::test]
async fn test_batch_knn_search_effort_matches_single(
    #[values("IVF_FLAT", "IVF_PQ", "IVF_SQ")] index_type: &str,
) {
    let dataset = adaptive_batch_dataset(index_type, false, MetricType::L2).await;
    let query_values = adaptive_batch_queries(&dataset).await;
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    let k = 10;

    for (effort, filter) in itertools::iproduct!([0.0, 0.25, 0.75, 1.0], [None, Some("i % 97 = 0")])
    {
        let mut scan = dataset.scan();
        configure_adaptive_scan(&mut scan, &queries, k, filter, None, true);
        scan.search_effort(effort).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ANNIvfBatch"),
            "{index_type} effort {effort} {filter:?}: got:\n{plan}"
        );
        let batch = scan.try_into_batch().await.unwrap();

        for query_index in 0..ADAPTIVE_QUERIES {
            let query = Float32Array::from(
                query_values[query_index * ADAPTIVE_DIM..(query_index + 1) * ADAPTIVE_DIM].to_vec(),
            );
            let mut single_scan = dataset.scan();
            configure_adaptive_scan(&mut single_scan, &query, k, filter, None, true);
            single_scan.search_effort(effort).unwrap();
            let single = single_scan.try_into_batch().await.unwrap();
            let batch_rows = rows_for_query(&batch, query_index);
            assert_eq!(
                batch_rows["i"].as_primitive::<Int32Type>().values(),
                single["i"].as_primitive::<Int32Type>().values(),
                "{index_type} effort {effort} {filter:?} query {query_index}: rows must match single-query"
            );
            assert_eq!(
                batch_rows[DIST_COL].as_primitive::<Float32Type>().values(),
                single[DIST_COL].as_primitive::<Float32Type>().values(),
                "{index_type} effort {effort} {filter:?} query {query_index}: distances must match single-query"
            );
        }
    }
}

#[tokio::test]
async fn test_batch_knn_adaptive_query_parallelism() {
    let dataset = adaptive_batch_dataset("IVF_FLAT", false, MetricType::L2).await;
    let query_values = adaptive_batch_queries(&dataset).await;
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    let filter = Some("i % 97 = 0");
    // (parallelism, uses_batch): auto, sequential, parallel, all CPUs.
    for (parallelism, uses_batch) in [(0, true), (1, true), (4, false), (-1, false)] {
        let mut scan = dataset.scan();
        configure_adaptive_scan(&mut scan, &queries, 10, filter, Some(3), true);
        scan.query_parallelism(parallelism);
        let plan = scan.explain_plan(false).await.unwrap();
        assert_eq!(
            plan.contains("ANNIvfBatch"),
            uses_batch,
            "parallelism {parallelism}: got:\n{plan}"
        );
        let batch = scan.try_into_batch().await.unwrap();
        assert_query_index_field(&batch);
        assert!(
            batch.num_rows() <= ADAPTIVE_QUERIES * 10,
            "parallelism {parallelism}"
        );
        // Parallel late search may admit partitions past the sequential cut, so
        // only the shared sequential path is held to single-query equality.
        if !uses_batch {
            continue;
        }
        for query_index in 0..ADAPTIVE_QUERIES {
            let query = Float32Array::from(
                query_values[query_index * ADAPTIVE_DIM..(query_index + 1) * ADAPTIVE_DIM].to_vec(),
            );
            let mut single_scan = dataset.scan();
            configure_adaptive_scan(&mut single_scan, &query, 10, filter, Some(3), true);
            single_scan.query_parallelism(parallelism);
            let single = single_scan.try_into_batch().await.unwrap();
            let batch_rows = rows_for_query(&batch, query_index);
            assert_eq!(
                batch_rows["i"].as_primitive::<Int32Type>().values(),
                single["i"].as_primitive::<Int32Type>().values(),
                "parallelism {parallelism} query {query_index}: rows must match single-query"
            );
            assert_eq!(
                batch_rows[DIST_COL].as_primitive::<Float32Type>().values(),
                single[DIST_COL].as_primitive::<Float32Type>().values(),
                "parallelism {parallelism} query {query_index}: distances must match single-query"
            );
        }
    }
}

/// Across delta segments the late search shares each query's found count,
/// so every query still reaches k rows without duplicates.
#[tokio::test]
async fn test_batch_knn_adaptive_nprobes_multiple_deltas() {
    let dataset = adaptive_batch_dataset("IVF_FLAT", true, MetricType::L2).await;
    let query_values = adaptive_batch_queries(&dataset).await;
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    let k = 10;

    for filter in [
        None,
        Some("i % 97 = 0"),
        // Matches live only in the appended delta, so the late search must advance it
        // alongside the first delta instead of exhausting the first delta beforehand.
        Some("i >= 2000 AND i % 7 = 0"),
    ] {
        let mut scan = dataset.scan();
        configure_adaptive_scan(&mut scan, &queries, k, filter, None, true);
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ANNIvfBatch"), "{filter:?}: got:\n{plan}");
        let batch = scan.try_into_batch().await.unwrap();
        assert_eq!(batch.num_rows(), ADAPTIVE_QUERIES * k, "{filter:?}");

        let mut hits = 0;
        for query_index in 0..ADAPTIVE_QUERIES {
            let batch_rows = rows_for_query(&batch, query_index);
            let ids: HashSet<i32> = batch_rows["i"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .collect();
            assert_eq!(
                ids.len(),
                k,
                "{filter:?} query {query_index} returned duplicate rows"
            );

            let query = Float32Array::from(
                query_values[query_index * ADAPTIVE_DIM..(query_index + 1) * ADAPTIVE_DIM].to_vec(),
            );
            if filter == Some("i >= 2000 AND i % 7 = 0") {
                // Only one delta can contribute rows, so the result is deterministic.
                let mut single_scan = dataset.scan();
                configure_adaptive_scan(&mut single_scan, &query, k, filter, None, true);
                let single = single_scan.try_into_batch().await.unwrap();
                assert_eq!(
                    batch_rows["i"].as_primitive::<Int32Type>().values(),
                    single["i"].as_primitive::<Int32Type>().values(),
                    "{filter:?} query {query_index}: batch rows must match single-query rows"
                );
            }

            let mut flat_scan = dataset.scan();
            configure_adaptive_scan(&mut flat_scan, &query, k, filter, None, false);
            let flat = flat_scan.try_into_batch().await.unwrap();
            hits += flat["i"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .filter(|i| ids.contains(i))
                .count();
        }
        let recall = hits as f32 / (ADAPTIVE_QUERIES * k) as f32;
        assert!(recall >= 0.5, "{filter:?}: recall {recall} below 0.5");
    }
}

#[rstest]
#[tokio::test]
async fn test_batch_knn_adaptive_metrics(
    #[values(MetricType::Cosine, MetricType::Dot)] metric: MetricType,
) {
    let dataset = adaptive_batch_dataset("IVF_FLAT", false, metric).await;
    let query_values = adaptive_batch_queries(&dataset).await;
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    for filter in [None, Some("i % 97 = 0")] {
        let mut scan = dataset.scan();
        configure_adaptive_scan(&mut scan, &queries, 10, filter, None, true);
        scan.distance_metric(metric);
        assert!(
            scan.explain_plan(false)
                .await
                .unwrap()
                .contains("ANNIvfBatch"),
            "{metric:?} {filter:?}"
        );
        let batch = scan.try_into_batch().await.unwrap();
        let mut hits = 0;
        for query_index in 0..ADAPTIVE_QUERIES {
            let query = Float32Array::from(
                query_values[query_index * ADAPTIVE_DIM..(query_index + 1) * ADAPTIVE_DIM].to_vec(),
            );
            let mut single_scan = dataset.scan();
            configure_adaptive_scan(&mut single_scan, &query, 10, filter, None, true);
            single_scan.distance_metric(metric);
            let single = single_scan.try_into_batch().await.unwrap();
            let rows = rows_for_query(&batch, query_index);
            assert_eq!(
                rows["i"].as_primitive::<Int32Type>().values(),
                single["i"].as_primitive::<Int32Type>().values(),
                "{metric:?} {filter:?} query {query_index}"
            );
            assert_eq!(
                rows[DIST_COL].as_primitive::<Float32Type>().values(),
                single[DIST_COL].as_primitive::<Float32Type>().values(),
                "{metric:?} {filter:?} query {query_index}"
            );

            let mut flat_scan = dataset.scan();
            configure_adaptive_scan(&mut flat_scan, &query, 10, filter, None, false);
            flat_scan.distance_metric(metric);
            let flat = flat_scan.try_into_batch().await.unwrap();
            let expected: HashSet<_> = flat["i"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .collect();
            hits += rows["i"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .filter(|id| expected.contains(id))
                .count();
        }
        assert_eq!(
            batch.num_rows(),
            ADAPTIVE_QUERIES * 10,
            "{metric:?} {filter:?}"
        );
        let recall = hits as f32 / (ADAPTIVE_QUERIES * 10) as f32;
        assert!(
            recall >= 0.5,
            "{metric:?} {filter:?}: recall {recall} below 0.5"
        );
    }
}

/// The filter selects only rows of the appended delta, so the original delta's
/// own prefilter selects nothing. Like single-query search, the batch must skip
/// that delta's late search and count it in `segments_skipped`.
#[tokio::test]
async fn test_batch_knn_adaptive_skips_delta_whose_prefilter_selects_nothing() {
    let dataset = adaptive_batch_dataset("IVF_FLAT", true, MetricType::L2).await;
    let query_values = adaptive_batch_queries(&dataset).await;
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    let filter = Some("i >= 2000 AND i % 7 = 0");
    let segments_skipped = |summary: &Option<ExecutionSummaryCounts>| {
        summary
            .as_ref()
            .and_then(|summary| {
                summary
                    .all_counts
                    .get(INDEX_SEGMENTS_SKIPPED_METRIC)
                    .copied()
            })
            .unwrap_or_default()
    };

    let batch_stats = Arc::new(Mutex::new(None));
    let collected = batch_stats.clone();
    let mut scan = dataset.scan();
    configure_adaptive_scan(&mut scan, &queries, 10, filter, None, true);
    scan.scan_stats_callback(Arc::new(move |summary| {
        *collected.lock().unwrap() = Some(summary.clone());
    }));
    assert!(
        scan.explain_plan(false)
            .await
            .unwrap()
            .contains("ANNIvfBatch")
    );
    let batch = scan.try_into_batch().await.unwrap();

    let single_stats = Arc::new(Mutex::new(None));
    let collected = single_stats.clone();
    let query = Float32Array::from(query_values[..ADAPTIVE_DIM].to_vec());
    let mut single_scan = dataset.scan();
    configure_adaptive_scan(&mut single_scan, &query, 10, filter, None, true);
    single_scan.scan_stats_callback(Arc::new(move |summary| {
        *collected.lock().unwrap() = Some(summary.clone());
    }));
    let single = single_scan.try_into_batch().await.unwrap();

    let batch_skipped = segments_skipped(&batch_stats.lock().unwrap());
    let single_skipped = segments_skipped(&single_stats.lock().unwrap());
    assert!(
        single_skipped > 0,
        "fixture must leave a delta the filter cannot reach"
    );
    assert_eq!(batch_skipped, single_skipped);
    let rows = rows_for_query(&batch, 0);
    assert_eq!(
        rows["i"].as_primitive::<Int32Type>().values(),
        single["i"].as_primitive::<Int32Type>().values()
    );
}

/// A scoped exact scalar predicate reaches the ANN scan as a hybrid prefilter
/// producer (`PrefilterUnionExec`): the scalar index masks the fragments it
/// covers and a row-ID read supplies the rest. The shared adaptive batch node
/// must consume that producer instead of falling back to per-query search, and
/// the mask must stay exact through the shared scan.
#[rstest]
#[case::explicit_fragments(true)]
#[case::partial_scalar_coverage(false)]
#[tokio::test]
async fn test_batch_knn_adaptive_hybrid_scalar_prefilter(#[case] explicit_fragments: bool) {
    // The predicate spans both ends of the middle fragments so the scan scope
    // and the predicate each exclude rows the other would admit.
    const FILTER: &str = "i >= 250 AND i < 1750";
    const SCOPE: std::ops::Range<i32> = 500..1500;
    let mut dataset = adaptive_batch_dataset("IVF_FLAT", false, MetricType::L2).await;
    let mut scalar_fragments = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect::<Vec<_>>();
    if !explicit_fragments {
        // The exact predicate then has no index coverage for the last two
        // fragments, so the union must read their row IDs through its second
        // child instead of dropping those fragments from the scan.
        scalar_fragments.truncate(2);
    }
    let segment = dataset
        .create_index_builder(&["i"], IndexType::BTree, &ScalarIndexParams::default())
        .name("i_idx".to_owned())
        .fragments(scalar_fragments)
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("i_idx", "i", vec![segment])
        .await
        .unwrap();

    let query_values = adaptive_batch_queries(&dataset).await;
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        ADAPTIVE_DIM as i32,
    )
    .unwrap();
    let k = 10;
    // Only the explicit case scopes the scan; a partial scalar index already
    // produces the union through its missing-fragment child.
    let selected = explicit_fragments.then(|| dataset.fragments()[1..3].to_vec());

    let mut scan = dataset.scan();
    configure_adaptive_scan(&mut scan, &queries, k, Some(FILTER), None, true);
    if let Some(fragments) = &selected {
        scan.with_fragments(fragments.clone());
    }
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ANNIvfBatch:"), "got:\n{plan}");
    assert!(
        !plan.contains("ANNSubIndex"),
        "the adaptive batch must not fall back to per-query search:\n{plan}"
    );
    // The union shape is what distinguishes the two producer paths: the
    // explicit case masks only the two selected fragments, while partial
    // coverage also evaluates the two fragments the scalar index omits.
    let expected_union = if explicit_fragments {
        "PrefilterUnion: scalar_fragments=2, evaluated_fragments=2"
    } else {
        "PrefilterUnion: scalar_fragments=2, evaluated_fragments=4"
    };
    assert!(
        plan.contains(expected_union),
        "expected `{expected_union}` in:\n{plan}"
    );

    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), ADAPTIVE_QUERIES * k);

    let mut hits = 0;
    let mut expected_total = 0;
    for query_index in 0..ADAPTIVE_QUERIES {
        let query = Float32Array::from(
            query_values[query_index * ADAPTIVE_DIM..(query_index + 1) * ADAPTIVE_DIM].to_vec(),
        );
        let mut single_scan = dataset.scan();
        configure_adaptive_scan(&mut single_scan, &query, k, Some(FILTER), None, true);
        if let Some(fragments) = &selected {
            single_scan.with_fragments(fragments.clone());
        }
        let single = single_scan.try_into_batch().await.unwrap();
        let rows = rows_for_query(&batch, query_index);
        assert_eq!(
            rows["i"].as_primitive::<Int32Type>().values(),
            single["i"].as_primitive::<Int32Type>().values(),
            "query {query_index}: batch rows must match single-query rows"
        );
        assert_eq!(
            rows[DIST_COL].as_primitive::<Float32Type>().values(),
            single[DIST_COL].as_primitive::<Float32Type>().values(),
            "query {query_index}: batch distances must match single-query"
        );
        // Eligibility comes from the mask the producer built, so validate it on
        // the rows the shared scan returned rather than trusting the plan.
        for id in rows["i"].as_primitive::<Int32Type>().values() {
            assert!(
                (250..1750).contains(id),
                "query {query_index}: row {id} violates `{FILTER}`"
            );
            if explicit_fragments {
                assert!(
                    SCOPE.contains(id),
                    "query {query_index}: row {id} is outside the selected fragments"
                );
            }
        }

        let mut flat_scan = dataset.scan();
        configure_adaptive_scan(&mut flat_scan, &query, k, Some(FILTER), None, false);
        if let Some(fragments) = &selected {
            flat_scan.with_fragments(fragments.clone());
        }
        let flat = flat_scan.try_into_batch().await.unwrap();
        let expected: HashSet<i32> = flat["i"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .collect();
        expected_total += expected.len();
        hits += rows["i"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .filter(|id| expected.contains(id))
            .count();
    }
    let recall = hits as f32 / expected_total as f32;
    assert!(recall >= 0.5, "recall {recall} below 0.5");
}
