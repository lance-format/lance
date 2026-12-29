// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow::array::as_primitive_array;
use arrow::datatypes::Int32Type;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt32Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Int32Array, ListArray,
    RecordBatch, RecordBatchIterator, StringArray, StructArray, UInt8Array, UInt32Array,
    UInt64Array,
};
use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use arrow_select::concat::concat_batches;
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryLimit, MemoryPool, MemoryReservation, PeakRecordingPool,
};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::display::DisplayableExecutionPlan;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
use datafusion::prelude::{SessionConfig, SessionContext};
use futures::TryStreamExt;
use lance_arrow::{FixedSizeListArrayExt, SchemaExt};
use lance_core::cache::{CacheActivity, CacheCodecImpl, CacheSnapshotMode, LanceCache};
use lance_core::datatypes::BlobHandling;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempStrDir;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{
    ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID, ROW_ID_FIELD_ID, ROW_LAST_UPDATED_AT_VERSION,
};
use lance_datafusion::exec::{
    ExecutionSummaryCounts, LanceExecutionOptions, collect_execution_metrics, execute_plan,
};
use lance_datafusion::utils::{BYTES_READ_METRIC, IOPS_METRIC, REQUESTS_METRIC};
use lance_datagen::{ArrayGeneratorExt, BatchCount, Dimension, RowCount, array, gen_batch};
use lance_file::version::LanceFileVersion;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::{BuiltinIndexType, InvertedIndexParams, ScalarIndexParams};
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::{RQBuildParams, RQRotationType};
use lance_index::vector::flat::index::FlatIndex;
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::sq::ScalarQuantizer;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_index::vector::storage::{DistCalculator, VectorStore};
use lance_index::vector::{ApproxMode, DIST_COL, Query, VectorIndex};
use lance_index::{INDEX_AUXILIARY_FILE_NAME, IndexType};
use lance_linalg::distance::{DistanceType, MetricType};
use lance_table_runtime::caches::RowIdSequenceKey;
use mock_instant::thread_local::MockClock;
use rand::{Rng, SeedableRng, rngs::StdRng};
use roaring::RoaringBitmap;
use rstest::rstest;

use crate::Error;
use crate::blob::{BlobArrayBuilder, blob_field};
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::optimize::remapping::remap_column_index;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::scanner::test_dataset::{
    TestVectorDataset, assert_query_index_field, batch_knn_two_queries, batch_row_ids,
    make_binary_vector_dataset,
};
use crate::dataset::scanner::{MetadataRequest, PageRequest, RowAddrMask, RowAddrTreeMap, Scanner};
use crate::dataset::tests::dataset_scanner_segments::FragmentVectorFixture;
use crate::dataset::transaction::Operation;
use crate::dataset::{Dataset, UpdateBuilder, WriteDestination, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::prefilter::DatasetPreFilter;
use crate::index::vector::ivf::v2::{IvfHnswSqIndex, PartitionEntry};
use crate::index::vector::{
    StageParams, VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, VectorIndexParams,
};
use crate::io::exec::PreFilterSource;
use crate::session::index_caches::{
    DSIndexCache, QuantizedRefinementCache, QuantizedRefinementOptions,
};
// Imported through the public `io::exec` re-export rather than the crate-private
// `knn` module, so the tests below cover that surface too.
use crate::io::exec::{ANNIvfBatchExec, ANNIvfSubIndexExec, QUERY_INDEX_COL};
use crate::utils::test::serializing_cache::SerializingCacheBackend;
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

#[rstest]
#[case::flat_postfilter(false, false)]
#[case::flat_prefilter(false, true)]
#[case::ivf_pq_postfilter(true, false)]
#[case::ivf_pq_prefilter(true, true)]
#[tokio::test]
async fn test_all_binary_vector_search_with_blob_filter(
    #[case] indexed: bool,
    #[case] prefilter: bool,
) {
    let num_rows = 32;
    let dim = 2;
    let has_blob = |row: usize| row % 3 != 1;
    let vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..num_rows).flat_map(|row| [row as f32; 2])),
        dim,
    )
    .unwrap();
    let mut blobs = BlobArrayBuilder::new(num_rows);
    for row in 0..num_rows {
        if has_blob(row) {
            blobs.push_bytes([row as u8; 16]).unwrap();
        } else {
            blobs.push_null().unwrap();
        }
    }
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("vec", vectors.data_type().clone(), false),
        blob_field("blobs", true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(vectors), blobs.finish().unwrap()],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Stable),
            max_rows_per_file: 16,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if indexed {
        let params = VectorIndexParams::ivf_pq(2, 4, 2, MetricType::L2, 2);
        dataset
            .create_index(&["vec"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();
    }

    let mut scan = dataset.scan();
    scan.nearest(
        "vec",
        &Float32Array::from(vec![0.0; dim as usize]),
        num_rows,
    )
    .unwrap()
    .minimum_nprobes(2)
    .prefilter(prefilter)
    .filter("blobs IS NOT NULL")
    .unwrap()
    .project(&["blobs", DIST_COL])
    .unwrap()
    .blob_handling(BlobHandling::AllBinary);
    let plan = scan.explain_plan(false).await.unwrap();
    assert_eq!(plan.contains("ANNSubIndex"), indexed, "{plan}");

    let result = scan.try_into_batch().await.unwrap();
    let result_schema = result.schema();
    assert_eq!(
        result_schema
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect::<Vec<_>>(),
        ["blobs", DIST_COL]
    );
    let distances = result[DIST_COL].as_primitive::<Float32Type>();
    assert_eq!(distances.null_count(), 0);
    assert!(distances.values().windows(2).all(|pair| pair[0] <= pair[1]));

    assert_eq!(result["blobs"].data_type(), &DataType::LargeBinary);
    let mut payloads = result["blobs"]
        .as_binary::<i64>()
        .iter()
        .collect::<Option<Vec<_>>>()
        .unwrap();
    let expected_rows = (0..num_rows).filter(|&row| has_blob(row));
    let expected_payloads = expected_rows
        .clone()
        .map(|row| [row as u8; 16])
        .collect::<Vec<_>>();
    if indexed {
        // PQ approximates distances and may change the order of close neighbors.
        payloads.sort_unstable();
    } else {
        let expected_distances = expected_rows
            .map(|row| 2.0 * (row * row) as f32)
            .collect::<Vec<_>>();
        assert_eq!(distances.values(), &expected_distances);
    }
    assert_eq!(
        payloads,
        expected_payloads
            .iter()
            .map(|payload| payload.as_slice())
            .collect::<Vec<_>>()
    );
}

#[rstest]
#[case::created("_row_created_at_version")]
#[case::updated("_row_last_updated_at_version")]
#[tokio::test]
async fn test_knn_version_projection(
    #[case] version_column: &str,
    #[values(false, true)] with_data: bool,
) {
    let data = RecordBatch::try_from_iter([
        (
            "i",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5])) as ArrayRef,
        ),
        (
            "vec",
            Arc::new(
                FixedSizeListArray::try_new_from_values(
                    Float32Array::from(vec![
                        0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0,
                    ]),
                    2,
                )
                .unwrap(),
            ) as ArrayRef,
        ),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data.slice(0, 3))], data.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 3,
            enable_stable_row_ids: true,
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(data.slice(3, 3))], data.schema()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let mut scanner = dataset.scan();
    scanner
        .nearest("vec", &Float32Array::from(vec![2.25, 0.0]), 3)
        .unwrap();
    scanner.use_index(false).with_row_id();
    let columns = if with_data {
        vec!["i", version_column]
    } else {
        vec![version_column]
    };
    scanner.project(&columns).unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 3);
    assert_eq!(
        batch[ROW_ID].as_primitive::<UInt64Type>().values(),
        &[2, 3, 1]
    );
    assert_eq!(
        batch[version_column].as_primitive::<UInt64Type>().values(),
        &[1, 2, 1]
    );
    if with_data {
        assert_eq!(batch["i"].as_primitive::<Int32Type>().values(), &[2, 3, 1]);
    }
}

#[rstest]
#[tokio::test]
async fn test_knn_nodes(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] build_index: bool,
) {
    let mut test_ds = TestVectorDataset::new(data_storage_version, stable_row_ids)
        .await
        .unwrap();
    if build_index {
        test_ds.make_vector_index().await.unwrap();
    }
    let dataset = &test_ds.dataset;

    let mut scan = dataset.scan();
    let key: Float32Array = (32..64).map(|v| v as f32).collect();
    scan.nearest("vec", &key, 5).unwrap();
    scan.refine(5);

    let batch = scan.try_into_batch().await.unwrap();

    assert_eq!(batch.num_rows(), 5);
    assert_eq!(
        batch.schema().as_ref(),
        &ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, true),
            ArrowField::new("s", DataType::Utf8, true),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    32,
                ),
                true,
            ),
            ArrowField::new(DIST_COL, DataType::Float32, true),
        ])
        .with_metadata(HashMap::from([(
            "dataset".to_string(),
            "vector".to_string()
        )]))
    );

    let expected_i = BTreeSet::from_iter(vec![1, 81, 161, 241, 321]);
    let column_i = batch.column_by_name("i").unwrap();
    let actual_i: BTreeSet<i32> = as_primitive_array::<Int32Type>(column_i.as_ref())
        .values()
        .iter()
        .copied()
        .collect();
    assert_eq!(expected_i, actual_i);
}

#[rstest]
#[case::flat(None)]
#[case::ivf_flat(Some(VectorIndexParams::with_ivf_flat_params(
    MetricType::L2,
    IvfBuildParams::new(2)
)))]
#[case::ivf_pq(Some(VectorIndexParams::ivf_pq(2, 4, 2, MetricType::L2, 2)))]
#[tokio::test]
async fn test_cross_column_refinement_candidates(
    #[case] index_params: Option<VectorIndexParams>,
    #[values(MetricType::L2, MetricType::Cosine, MetricType::Dot)] metric: MetricType,
) {
    let mut dataset = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("coarse", array::rand_vec::<Float32Type>(Dimension::from(4)))
        .col("full", array::rand_vec::<Float32Type>(Dimension::from(8)))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(32))
        .await
        .unwrap();
    if let Some(params) = &index_params {
        dataset
            .create_index(&["coarse"], IndexType::Vector, None, params, false)
            .await
            .unwrap();
    }
    let coarse_query = Float32Array::from(vec![0.1, 0.2, 0.3, 0.4]);
    let full_query = Float32Array::from(vec![0.4, 0.3, 0.2, 0.1, 0.5, 0.6, 0.7, 0.8]);
    let candidates = dataset
        .scan()
        .nearest("coarse", &coarse_query, 12)
        .unwrap()
        .distance_metric(MetricType::L2)
        .nprobes(2)
        .project(&["id", "full"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(candidates.num_rows(), 12);

    let vectors = candidates["full"].as_fixed_size_list();
    let ids = candidates["id"].as_primitive::<Int32Type>();
    let mut expected = (0..candidates.num_rows())
        .map(|i| {
            let vector = vectors.value(i);
            let vector = vector.as_primitive::<Float32Type>();
            let pairs = vector.values().iter().zip(full_query.values().iter());
            let dot = pairs
                .clone()
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>();
            let distance = match metric {
                MetricType::L2 => pairs
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                    .sum(),
                MetricType::Cosine => {
                    let norm = vector
                        .values()
                        .iter()
                        .map(|&value| f64::from(value).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    let query_norm = full_query
                        .values()
                        .iter()
                        .map(|&value| f64::from(value).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    1.0 - dot / (norm * query_norm)
                }
                MetricType::Dot => 1.0 - dot,
                _ => unreachable!(),
            };
            (ids.value(i), distance as f32)
        })
        .collect::<Vec<_>>();
    expected.sort_by(|left, right| left.1.total_cmp(&right.1).then(left.0.cmp(&right.0)));
    expected.truncate(6);

    let mut scan = dataset.scan();
    scan.nearest("coarse", &coarse_query, 6)
        .unwrap()
        .distance_metric(MetricType::L2)
        .nprobes(2)
        .refine(2)
        .with_refine_column("full", &full_query, metric)
        .unwrap()
        .project(&["id", DIST_COL])
        .unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    if index_params.is_some() {
        assert!(plan.contains("ANNSubIndex"), "{plan}");
        // Quantized candidates go directly to final-space scoring.
        assert_eq!(plan.matches("KNNVectorDistance").count(), 1, "{plan}");
    }

    let result = scan.try_into_batch().await.unwrap();
    let actual_ids = result["id"].as_primitive::<Int32Type>();
    let actual_distances = result[DIST_COL].as_primitive::<Float32Type>();
    assert_eq!(result.num_rows(), expected.len());
    for (i, (id, distance)) in expected.iter().enumerate() {
        assert_eq!(actual_ids.value(i), *id);
        assert!((actual_distances.value(i) - distance).abs() < 1e-5);
    }
    assert!(result.schema().column_with_name("full").is_none());
    assert!(result.schema().column_with_name("coarse").is_none());
}

#[tokio::test]
async fn test_cross_column_refinement_validation_and_reset() {
    let dataset = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("coarse", array::rand_vec::<Float32Type>(Dimension::from(4)))
        .col("full", array::rand_vec::<Float32Type>(Dimension::from(8)))
        .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(8))
        .await
        .unwrap();
    let coarse = Float32Array::from(vec![0.1; 4]);
    let full = Float32Array::from(vec![0.1; 8]);

    let mut scan = dataset.scan();
    let error = scan
        .with_refine_column("full", &full, MetricType::Cosine)
        .err()
        .unwrap();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("nearest must be set"));

    scan.nearest("coarse", &coarse, 2).unwrap();
    let error = scan
        .with_refine_column("id", &full, MetricType::Cosine)
        .err()
        .unwrap();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("vector"));

    let wrong_type = arrow_array::Float64Array::from(vec![0.1; 8]);
    let error = scan
        .with_refine_column("full", &wrong_type, MetricType::Cosine)
        .err()
        .unwrap();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("Float32"));

    scan.with_refine_column("full", &full, MetricType::Cosine)
        .unwrap();
    let error = scan.explain_plan(false).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("positive refine_factor"));

    scan.refine(0);
    let error = scan.explain_plan(false).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("positive refine_factor"));

    let mut overflow = dataset.scan();
    overflow
        .nearest("coarse", &coarse, usize::MAX)
        .unwrap()
        .refine(2)
        .with_refine_column("full", &full, MetricType::Cosine)
        .unwrap();
    let error = overflow.explain_plan(false).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("overflows"));

    scan.nearest("coarse", &coarse, 2).unwrap();
    scan.explain_plan(false).await.unwrap();
}

#[rstest]
#[tokio::test]
async fn test_cross_column_refinement_sliced_batch_query(#[values(false, true)] build_index: bool) {
    let mut dataset = gen_batch()
        .col("coarse", array::rand_vec::<Float32Type>(Dimension::from(4)))
        .col("full", array::rand_vec::<Float32Type>(Dimension::from(8)))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(8))
        .await
        .unwrap();
    if build_index {
        dataset
            .create_index(
                &["coarse"],
                IndexType::Vector,
                None,
                &VectorIndexParams::ivf_flat(2, MetricType::L2),
                false,
            )
            .await
            .unwrap();
    }

    let coarse_values =
        Float32Array::from((1..9).map(|value| value as f32 / 10.0).collect::<Vec<_>>());
    let coarse = FixedSizeListArray::try_new_from_values(coarse_values, 4).unwrap();
    let full_values = Float32Array::from((0..32).map(|value| value as f32).collect::<Vec<_>>());
    let full = FixedSizeListArray::try_new_from_values(full_values, 8)
        .unwrap()
        .slice(1, 2);

    let mut scan = dataset.scan();
    scan.nearest("coarse", &coarse, 2)
        .unwrap()
        .nprobes(2)
        .refine(2)
        .with_refine_column("full", &full, MetricType::L2)
        .unwrap()
        .project(&[DIST_COL])
        .unwrap()
        .with_row_id();
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 4);
    assert_eq!(
        batch[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
        &[0, 0, 1, 1]
    );

    for query_index in 0..coarse.len() {
        let mut single = dataset.scan();
        single
            .nearest("coarse", coarse.value(query_index).as_ref(), 2)
            .unwrap()
            .nprobes(2)
            .refine(2)
            .with_refine_column("full", full.value(query_index).as_ref(), MetricType::L2)
            .unwrap()
            .project(&[DIST_COL])
            .unwrap()
            .with_row_id();
        let single = single.try_into_batch().await.unwrap();
        let query_batch = batch.slice(query_index * 2, 2);
        assert_eq!(
            query_batch[ROW_ID].as_primitive::<UInt64Type>().values(),
            single[ROW_ID].as_primitive::<UInt64Type>().values()
        );
        assert_eq!(
            query_batch[DIST_COL].as_primitive::<Float32Type>().values(),
            single[DIST_COL].as_primitive::<Float32Type>().values()
        );
    }
}

async fn nested_vector_test_dataset(dim: u32, two_levels: bool) -> (TempStrDir, Dataset) {
    let path = TempStrDir::default();
    let vec_field = ArrowField::new(
        "vec",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            dim as i32,
        ),
        true,
    );
    let sibling = Arc::new(ArrowField::new("sibling", DataType::Int32, false));
    let leaves = vec![Arc::new(vec_field.clone()), sibling.clone()].into();
    let inner = Arc::new(
        ArrowField::new("inner", DataType::Struct(leaves), true)
            .with_metadata(HashMap::from([("role".into(), "embedding".into())])),
    );
    let payload_type = if two_levels {
        DataType::Struct(vec![inner.clone()].into())
    } else {
        inner.data_type().clone()
    };
    let payload_field = ArrowField::new("payload", payload_type, true);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("i", DataType::Int32, true),
        payload_field.clone(),
    ]));

    let batches: Vec<RecordBatch> = (0..5)
        .map(|batch_idx| {
            let vector_values: Float32Array = (0..dim * 80).map(|v| v as f32).collect();
            let vectors =
                FixedSizeListArray::try_new_from_values(vector_values, dim as i32).unwrap();
            let payload = StructArray::from(vec![
                (Arc::new(vec_field.clone()), Arc::new(vectors) as ArrayRef),
                (
                    sibling.clone(),
                    Arc::new(Int32Array::from_iter_values(
                        batch_idx * 80..(batch_idx + 1) * 80,
                    )) as ArrayRef,
                ),
            ]);
            let payload = if two_levels {
                StructArray::from(vec![(inner.clone(), Arc::new(payload) as ArrayRef)])
            } else {
                payload
            };
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(
                        batch_idx * 80..(batch_idx + 1) * 80,
                    )),
                    Arc::new(payload),
                ],
            )
            .unwrap()
        })
        .collect();

    let params = WriteParams {
        max_rows_per_group: 10,
        max_rows_per_file: 200,
        data_storage_version: Some(LanceFileVersion::Stable),
        enable_stable_row_ids: true,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let dataset = Dataset::write(reader, &path, Some(params)).await.unwrap();
    (path, dataset)
}

async fn escaped_nested_vector_test_dataset(dim: u32) -> (TempStrDir, Dataset) {
    let path = TempStrDir::default();
    let vec_field = ArrowField::new(
        "vec.with.dot",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            dim as i32,
        ),
        true,
    );
    let payload_field = ArrowField::new(
        "payload",
        DataType::Struct(vec![vec_field.clone()].into()),
        true,
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("i", DataType::Int32, true),
        payload_field.clone(),
    ]));

    let batches: Vec<RecordBatch> = (0..5)
        .map(|batch_idx| {
            let vector_values: Float32Array = (0..dim * 80).map(|v| v as f32).collect();
            let vectors =
                FixedSizeListArray::try_new_from_values(vector_values, dim as i32).unwrap();
            let payload = StructArray::from(vec![(
                Arc::new(vec_field.clone()),
                Arc::new(vectors) as ArrayRef,
            )]);
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(
                        batch_idx * 80..(batch_idx + 1) * 80,
                    )),
                    Arc::new(payload),
                ],
            )
            .unwrap()
        })
        .collect();

    let params = WriteParams {
        max_rows_per_group: 10,
        max_rows_per_file: 200,
        data_storage_version: Some(LanceFileVersion::Stable),
        enable_stable_row_ids: true,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let dataset = Dataset::write(reader, &path, Some(params)).await.unwrap();
    (path, dataset)
}

fn assert_batch_knn_output_has_no_vector(batch: &RecordBatch, vector_column: &str) {
    assert!(
        batch.schema().column_with_name(vector_column).is_none(),
        "batch flat KNN output must not include vector column '{vector_column}' when it is not projected; columns: {:?}",
        batch.schema().field_names()
    );
}

async fn assert_batch_matches_single_queries(
    dataset: &Dataset,
    batch: &RecordBatch,
    query_values: &[f32],
    k: usize,
    use_index: bool,
    distance_range: Option<(Option<f32>, Option<f32>)>,
    fixed_nprobes: Option<usize>,
) {
    let query_count = query_values.len() / 32;
    assert_eq!(batch.num_rows(), query_count * k);

    for query_index in 0..query_count {
        let query =
            Float32Array::from(query_values[query_index * 32..(query_index + 1) * 32].to_vec());
        let mut scan = dataset.scan();
        scan.nearest("vec", &query, k).unwrap();
        scan.use_index(use_index);
        // Pin nprobes to match the batch query: the single-query indexed path
        // otherwise adaptively expands nprobes, which would make equivalence
        // depend on data distribution rather than be guaranteed.
        if let Some(nprobes) = fixed_nprobes {
            scan.minimum_nprobes(nprobes).maximum_nprobes(nprobes);
        }
        if let Some((lower, upper)) = distance_range {
            scan.distance_range(lower, upper);
        }
        scan.project(&["i"]).unwrap();
        let single = scan.try_into_batch().await.unwrap();

        let query_indices = batch[QUERY_INDEX_COL].as_primitive::<Int32Type>();
        let mask = BooleanArray::from_iter(
            query_indices
                .iter()
                .map(|value| value.map(|value| value == query_index as i32)),
        );
        let batch_slice = arrow::compute::filter_record_batch(batch, &mask).unwrap();
        assert_eq!(
            batch_slice["i"].as_primitive::<Int32Type>().values(),
            single["i"].as_primitive::<Int32Type>().values()
        );
        assert_eq!(
            batch_slice[DIST_COL].as_primitive::<Float32Type>().values(),
            single[DIST_COL].as_primitive::<Float32Type>().values()
        );
    }
}

#[tokio::test]
async fn test_batch_knn_flat() {
    let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    let dataset = &test_ds.dataset;
    let k = 2;

    let (queries, query_values) = batch_knn_two_queries();
    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    scan.use_index(false);
    scan.project(&["i"]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("KNNVectorDistance: queries=2"),
        "expected flat batch KNN plan, got:\n{}",
        plan
    );
    assert!(
        !plan.contains("ANNSubIndex"),
        "flat batch KNN should not use ANN index, got:\n{}",
        plan
    );
    assert!(
        !plan.contains("SortExec: TopK(fetch="),
        "batch flat KNN must not truncate to k rows globally, got:\n{}",
        plan
    );

    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    assert_batch_knn_output_has_no_vector(&batch, "vec");
    assert_eq!(
        batch.num_rows(),
        2 * k,
        "batch flat KNN must return k rows per query vector"
    );
    assert_eq!(
        batch[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
        &[0, 0, 1, 1]
    );
    let query_indices = batch[QUERY_INDEX_COL].as_primitive::<Int32Type>();
    for query_index in 0..2 {
        let rows_for_query = query_indices
            .iter()
            .filter(|value| *value == Some(query_index))
            .count();
        assert_eq!(
            rows_for_query, k,
            "query_index {query_index} should have exactly {k} rows"
        );
    }
    assert_batch_matches_single_queries(dataset, &batch, &query_values, k, false, None, None).await;

    let mut scan_with_vec = dataset.scan();
    scan_with_vec.nearest("vec", &queries, k).unwrap();
    scan_with_vec.use_index(false);
    scan_with_vec.project(&["i", "vec"]).unwrap();
    let batch_with_vec = scan_with_vec.try_into_batch().await.unwrap();
    assert!(
        batch_with_vec.schema().column_with_name("vec").is_some(),
        "batch flat KNN should return vector column when projected"
    );
    assert_batch_matches_single_queries(
        dataset,
        &batch_with_vec,
        &query_values,
        k,
        false,
        None,
        None,
    )
    .await;

    let query_values_one = (32..64).map(|v| v as f32).collect::<Vec<_>>();
    let queries_one =
        FixedSizeListArray::try_new_from_values(Float32Array::from(query_values_one.clone()), 32)
            .unwrap();
    let mut scan = dataset.scan();
    scan.nearest("vec", &queries_one, k).unwrap();
    scan.use_index(false);
    scan.project(&["i"]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("KNNVectorDistance: queries=1"),
        "single-vector batch query should use batch KNN path, got:\n{}",
        plan
    );
    assert!(
        !plan.contains("SortExec: TopK(fetch="),
        "batch KNN must not apply per-query SortExec top-k, got:\n{}",
        plan
    );

    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    assert_batch_knn_output_has_no_vector(&batch, "vec");
    assert_eq!(
        batch[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
        &[0, 0]
    );
}

#[tokio::test]
async fn test_batch_knn_flat_omits_vector_without_projection() {
    let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    let dataset = &test_ds.dataset;
    let k = 2;
    let (queries, query_values) = batch_knn_two_queries();

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    scan.use_index(false);
    scan.project(&["i"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    assert_batch_knn_output_has_no_vector(&batch, "vec");
    assert_query_index_field(&batch);
    assert!(batch.schema().column_with_name("i").is_some());
    assert!(batch.schema().column_with_name(DIST_COL).is_some());
    assert_batch_matches_single_queries(dataset, &batch, &query_values, k, false, None, None).await;

    let mut scan_rowid_only = dataset.scan();
    scan_rowid_only.nearest("vec", &queries, k).unwrap();
    scan_rowid_only.use_index(false);
    scan_rowid_only.project(&[ROW_ID]).unwrap();
    let batch_rowid_only = scan_rowid_only.try_into_batch().await.unwrap();
    assert_batch_knn_output_has_no_vector(&batch_rowid_only, "vec");
    assert!(batch_rowid_only.schema().column_with_name(ROW_ID).is_some());
    assert!(batch_rowid_only.schema().column_with_name("i").is_none());

    let mut scan_with_vec = dataset.scan();
    scan_with_vec.nearest("vec", &queries, k).unwrap();
    scan_with_vec.use_index(false);
    scan_with_vec.project(&["vec"]).unwrap();
    let batch_with_vec = scan_with_vec.try_into_batch().await.unwrap();
    assert!(
        batch_with_vec.schema().column_with_name("vec").is_some(),
        "batch flat KNN must include vector column when vec is projected"
    );
}

#[tokio::test]
async fn test_batch_knn_flat_filter_keeps_non_vector_columns() {
    let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    let dataset = &test_ds.dataset;
    let k = 2;
    let (queries, query_values) = batch_knn_two_queries();

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    scan.use_index(false);
    scan.filter("i >= 0").unwrap();
    scan.project(&["i"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();

    assert_query_index_field(&batch);
    assert_batch_knn_output_has_no_vector(&batch, "vec");
    assert!(batch.schema().column_with_name("i").is_some());

    let query_indices = batch[QUERY_INDEX_COL].as_primitive::<Int32Type>();
    for query_index in 0..2 {
        let query =
            Float32Array::from(query_values[query_index * 32..(query_index + 1) * 32].to_vec());
        let mut single = dataset.scan();
        single.nearest("vec", &query, k).unwrap();
        single.use_index(false);
        single.filter("i >= 0").unwrap();
        single.project(&["i"]).unwrap();
        let single_batch = single.try_into_batch().await.unwrap();

        let mask = BooleanArray::from_iter(
            query_indices
                .iter()
                .map(|value| value.map(|value| value == query_index as i32)),
        );
        let batch_slice = arrow::compute::filter_record_batch(&batch, &mask).unwrap();
        assert_eq!(
            batch_slice["i"].as_primitive::<Int32Type>().values(),
            single_batch["i"].as_primitive::<Int32Type>().values()
        );
    }
}

#[tokio::test]
async fn test_batch_knn_flat_nested_vector_projection() {
    const VECTOR_COLUMN: &str = "payload.vec";
    let (_tmp, dataset) = nested_vector_test_dataset(32, false).await;
    let k = 2;
    let (queries, _query_values) = batch_knn_two_queries();

    let mut scan = dataset.scan();
    scan.nearest(VECTOR_COLUMN, &queries, k).unwrap();
    scan.use_index(false);
    scan.project(&["i"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    assert_batch_knn_output_has_no_vector(&batch, VECTOR_COLUMN);
    assert_eq!(batch.num_rows(), 2 * k);
    assert!(batch.schema().column_with_name("i").is_some());

    let mut scan_with_vec = dataset.scan();
    scan_with_vec.nearest(VECTOR_COLUMN, &queries, k).unwrap();
    scan_with_vec.use_index(false);
    scan_with_vec.project(&[VECTOR_COLUMN]).unwrap();
    let batch_with_vec = scan_with_vec.try_into_batch().await.unwrap();
    assert!(
        batch_with_vec
            .schema()
            .column_with_name(VECTOR_COLUMN)
            .is_some(),
        "batch flat KNN must include nested vector column when projected; columns: {:?}",
        batch_with_vec.schema().field_names()
    );
}

#[tokio::test]
async fn test_batch_knn_flat_escaped_nested_vector_projection() {
    const VECTOR_COLUMN: &str = "payload.`vec.with.dot`";
    let (_tmp, dataset) = escaped_nested_vector_test_dataset(32).await;
    let k = 2;
    let (queries, _) = batch_knn_two_queries();

    let mut scan = dataset.scan();
    scan.nearest(VECTOR_COLUMN, &queries, k).unwrap();
    scan.use_index(false);
    scan.project(&["i"]).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    assert_batch_knn_output_has_no_vector(&batch, VECTOR_COLUMN);
    assert_eq!(batch.num_rows(), 2 * k);
    assert!(batch.schema().column_with_name("i").is_some());

    let mut scan_with_vec = dataset.scan();
    scan_with_vec.nearest(VECTOR_COLUMN, &queries, k).unwrap();
    scan_with_vec.use_index(false);
    scan_with_vec.project(&[VECTOR_COLUMN]).unwrap();
    let batch_with_vec = scan_with_vec.try_into_batch().await.unwrap();
    assert!(
        batch_with_vec
            .schema()
            .column_with_name(VECTOR_COLUMN)
            .is_some(),
        "batch flat KNN must include escaped nested vector column when projected; columns: {:?}",
        batch_with_vec.schema().field_names()
    );
}

#[tokio::test]
async fn test_batch_knn_flat_projects_row_id_and_row_addr_without_vector() {
    let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    let dataset = &test_ds.dataset;
    let k = 2;
    let (queries, _) = batch_knn_two_queries();

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    scan.use_index(false);
    scan.project(&[ROW_ID]).unwrap();
    scan.with_row_address();

    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    assert_batch_knn_output_has_no_vector(&batch, "vec");
    assert_eq!(batch.num_rows(), 2 * k);
    assert!(batch.schema().column_with_name(ROW_ID).is_some());
    assert!(batch.schema().column_with_name(ROW_ADDR).is_some());
    assert!(batch.schema().column_with_name(DIST_COL).is_some());
    assert_eq!(
        batch[ROW_ADDR].as_primitive::<UInt64Type>().null_count(),
        0,
        "row addresses should be materialized for all top-k rows"
    );
}

#[rstest]
#[case::whole_dataset(false)]
#[case::fragments_first(true)]
#[tokio::test]
async fn test_primitive_query_length_multiple_of_dim_is_rejected(#[case] has_fragments: bool) {
    let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    let dataset = &test_ds.dataset;
    let q: Float32Array = (32..96).map(|v| v as f32).collect();

    let mut scanner = dataset.scan();
    if has_fragments {
        scanner.with_fragments(vec![dataset.fragments()[0].clone()]);
    }
    let Err(err) = scanner.nearest("vec", &q, 2) else {
        panic!("expected primitive query length mismatch error");
    };
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(
        err.to_string()
            .contains("query dim(64) doesn't match the column vec vector dim(32)"),
        "unexpected error: {err}"
    );
}

async fn dataset_with_query_index_column() -> (TempStrDir, Dataset) {
    let path = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("i", DataType::Int32, true),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                32,
            ),
            true,
        ),
        ArrowField::new(QUERY_INDEX_COL, DataType::UInt32, true),
    ]));
    let vector_values: Float32Array = (0..32 * 80).map(|v| v as f32).collect();
    let vectors = FixedSizeListArray::try_new_from_values(vector_values, 32).unwrap();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..80)),
            Arc::new(vectors),
            Arc::new(UInt32Array::from_iter((0..80).map(|v| v as u32))),
        ],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(std::iter::once(Ok(batch)), schema.clone()),
        &path,
        None,
    )
    .await
    .unwrap();
    (path, dataset)
}

#[tokio::test]
async fn test_batch_knn_rejects_dataset_query_index_column() {
    let (_tmp, dataset) = dataset_with_query_index_column().await;
    let (queries, _) = batch_knn_two_queries();
    let err = match dataset.scan().nearest("vec", &queries, 2) {
        Err(err) => err.to_string(),
        Ok(_) => panic!("expected reserved query_index column error"),
    };
    assert!(err.contains(QUERY_INDEX_COL), "unexpected error: {err}");
}

#[tokio::test]
async fn test_single_knn_projects_dataset_query_index_column() {
    let (_tmp, dataset) = dataset_with_query_index_column().await;
    let q: Float32Array = (32..64).map(|v| v as f32).collect();

    let mut scan = dataset.scan();
    scan.nearest("vec", &q, 2).unwrap();
    scan.use_index(false);
    scan.project(&["i"]).unwrap();
    let without_query_index = scan.try_into_batch().await.unwrap();

    let mut scan = dataset.scan();
    scan.nearest("vec", &q, 2).unwrap();
    scan.use_index(false);
    scan.project(&["i", QUERY_INDEX_COL]).unwrap();
    let with_query_index = scan.try_into_batch().await.unwrap();

    assert_eq!(without_query_index.num_rows(), 2);
    assert_eq!(
        without_query_index["i"]
            .as_primitive::<Int32Type>()
            .values(),
        with_query_index["i"].as_primitive::<Int32Type>().values()
    );
    assert_eq!(
        with_query_index[QUERY_INDEX_COL]
            .as_primitive::<UInt32Type>()
            .null_count(),
        0
    );
}

#[tokio::test]
async fn test_batch_knn_flat_respects_distance_range() {
    let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    let dataset = &test_ds.dataset;
    let (queries, query_values) = batch_knn_two_queries();

    let batch = dataset
        .scan()
        .nearest("vec", &queries, 2)
        .unwrap()
        .use_index(false)
        .distance_range(Some(1.0), None)
        .project(&["i"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(
        batch[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
        &[0, 0, 1, 1]
    );
    assert_batch_matches_single_queries(
        dataset,
        &batch,
        &query_values,
        2,
        false,
        Some((Some(1.0), None)),
        None,
    )
    .await;
}

#[rstest]
#[case::batch(false, "ANNIvfBatch:", &[4, 5, 6, 7], &[1, 2])]
#[case::warp(true, "Warp:", &[4, 5], &[1])]
#[tokio::test]
async fn top_k_loads_row_ids_only_for_hit_fragments(
    #[case] multivector: bool,
    #[case] node: &str,
    #[case] expected_ids: &[u64],
    #[case] expected_fragments: &[u64],
) {
    // One fragment pointing away from both queries, then one per query.
    let vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![
            -1., -1., -2., -1., -1., -2., 1., 0., 2., 1., 1., 1., 0., 1., -1., 2., -1., 1.,
        ]),
        2,
    )
    .unwrap();
    let column: ArrayRef = if multivector {
        Arc::new(ListArray::new(
            Arc::new(ArrowField::new("item", vectors.data_type().clone(), true)),
            OffsetBuffer::from_lengths(vec![1; vectors.len()]),
            Arc::new(vectors),
            None,
        ))
    } else {
        Arc::new(vectors)
    };
    let batch = RecordBatch::try_from_iter([("vec", column)]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "true")])
        .await
        .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(1, DistanceType::Cosine),
            false,
        )
        .await
        .unwrap();
    // Delete the exact match for the first query, leaving two hits in its fragment.
    dataset.delete("_rowid = 3").await.unwrap();

    let queries =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1., 0., 0., 1.]), 2)
            .unwrap();
    let mut scan = dataset.scan();
    let query = if multivector {
        queries.slice(0, 1)
    } else {
        queries
    };
    scan.nearest("vec", &query, 2)
        .unwrap()
        .distance_metric(DistanceType::Cosine)
        .nprobes(1);
    scan.project(&[ROW_ID]).unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains(node), "{plan}");

    dataset.table_state.metadata_cache.clear().await;
    let hits = scan.try_into_batch().await.unwrap();
    assert_eq!(batch_row_ids(&hits), expected_ids);
    let mut loaded = Vec::new();
    for fragment in dataset.fragments().iter() {
        let key = RowIdSequenceKey {
            fragment_id: fragment.id,
            row_id_meta: fragment.row_id_meta.as_ref().unwrap(),
            lineage_file: fragment.row_lineage_file(ROW_ID_FIELD_ID).unwrap(),
        };
        if dataset
            .table_state
            .metadata_cache
            .get_with_key(&key)
            .await
            .is_some()
        {
            loaded.push(fragment.id);
        }
    }
    assert_eq!(loaded, expected_fragments);
}

#[tokio::test]
async fn test_batch_knn_indexed() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();
    let dataset = &test_ds.dataset;
    let (queries, query_values) = batch_knn_two_queries();

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, 2).unwrap();
    // Probe both partitions (minimum == maximum) so the per-query top-k is
    // merged across multiple partitions and the batch result is
    // deterministically equivalent to repeated single-query search (which
    // would otherwise adaptively expand nprobes).
    scan.minimum_nprobes(2).maximum_nprobes(2);
    scan.project(&["i"]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNIvfBatch"),
        "IVF batch KNN should use the shared-scan batch node, got:\n{}",
        plan
    );
    assert!(
        !plan.contains("ANNSubIndex"),
        "IVF batch KNN should not fall back to per-query ANN search, got:\n{}",
        plan
    );
    assert!(
        !plan.contains("KNNVectorDistance: queries=2"),
        "indexed batch KNN should not force the flat batch path, got:\n{}",
        plan
    );

    // The batch node loads each probed partition once and scores every query
    // that probes it, so it must report the *distinct* partitions read: with
    // 2 partitions and fixed bounds of 2, both queries probe both partitions, so the
    // union is 2 -- not the per-query sum (2 queries x 2 = 4), and never 0
    // (which is what a dropped metric would show). This guards the observed
    // `partitions_searched` against silently regressing to either.
    let analyzed = scan.analyze_plan().await.unwrap();
    let batch_line = analyzed
        .lines()
        .find(|line| line.contains("ANNIvfBatch"))
        .expect("analyzed plan should contain the ANNIvfBatch node");
    assert!(
        batch_line.contains("partitions_searched=2"),
        "batch node must report the distinct partitions searched, got:\n{}",
        batch_line
    );

    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    assert_eq!(
        batch[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
        &[0, 0, 1, 1]
    );
    // Shared-scan batch search must return the same rows/distances as
    // issuing the queries one at a time against the index.
    assert_batch_matches_single_queries(dataset, &batch, &query_values, 2, true, None, Some(2))
        .await;

    let batch = dataset
        .scan()
        .nearest("vec", &queries, 2)
        .unwrap()
        .minimum_nprobes(2)
        .maximum_nprobes(2)
        .distance_range(Some(1.0), None)
        .project(&["i"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_batch_matches_single_queries(
        dataset,
        &batch,
        &query_values,
        2,
        true,
        Some((Some(1.0), None)),
        Some(2),
    )
    .await;
}

async fn single_partition_fixture(index: IndexType, stable_row_ids: bool) -> TestVectorDataset {
    single_partition_fixture_with_metric(index, MetricType::L2, stable_row_ids).await
}

async fn single_partition_fixture_with_metric(
    index: IndexType,
    metric: MetricType,
    stable_row_ids: bool,
) -> TestVectorDataset {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, stable_row_ids)
        .await
        .unwrap();
    let ivf = IvfBuildParams::new(1);
    let hnsw = HnswBuildParams::default().num_edges(4).ef_construction(16);
    let pq = PQBuildParams::new(2, 8);
    let sq = SQBuildParams::default();
    let rq = RQBuildParams::with_rotation_type(8, RQRotationType::Fast);
    let params = match index {
        IndexType::IvfFlat => VectorIndexParams::ivf_flat(1, metric),
        IndexType::IvfPq => VectorIndexParams::with_ivf_pq_params(metric, ivf, pq),
        IndexType::IvfSq => VectorIndexParams::with_ivf_sq_params(metric, ivf, sq),
        IndexType::IvfRq => VectorIndexParams::with_ivf_rq_params(metric, ivf, rq),
        IndexType::IvfHnswFlat => VectorIndexParams::ivf_hnsw(metric, ivf, hnsw),
        IndexType::IvfHnswPq => VectorIndexParams::with_ivf_hnsw_pq_params(metric, ivf, hnsw, pq),
        IndexType::IvfHnswSq => VectorIndexParams::with_ivf_hnsw_sq_params(metric, ivf, hnsw, sq),
        IndexType::IvfHnswRq => VectorIndexParams::with_ivf_hnsw_rq_params(metric, ivf, hnsw, rq),
        _ => unreachable!(),
    };
    fixture
        .dataset
        .create_index(&["vec"], IndexType::Vector, None, &params, false)
        .await
        .unwrap();
    fixture
}

#[rstest]
#[case::flat(IndexType::IvfFlat)]
#[case::pq(IndexType::IvfPq)]
#[case::sq(IndexType::IvfSq)]
#[case::rq(IndexType::IvfRq)]
#[case::hnsw_flat(IndexType::IvfHnswFlat)]
#[case::hnsw_pq(IndexType::IvfHnswPq)]
#[case::hnsw_sq(IndexType::IvfHnswSq)]
#[case::hnsw_rq(IndexType::IvfHnswRq)]
#[tokio::test]
async fn test_batch_knn_indexed_shares_unindexed_vector_reads(#[case] index: IndexType) {
    let mut fixture = single_partition_fixture(index, true).await;
    fixture.append_data_with_range(400, 912).await.unwrap();
    let ds = &fixture.dataset;
    // RQ can share a fixed probe only when the indexed hits need no exact merge.
    let (keys, _) = batch_knn_two_queries();
    let mut scan = ds.scan();
    scan.nearest("vec", &keys, 4).unwrap().nprobes(1);
    let mixed = scan.create_plan().await.unwrap();
    let indexed = scan.fast_search().create_plan().await.unwrap();
    let shared = matches!(
        index,
        IndexType::IvfFlat | IndexType::IvfPq | IndexType::IvfSq
    );
    assert_eq!(find_ann_ivf_batch_exec(mixed.as_ref()).is_some(), shared);
    assert_eq!(
        find_ann_ivf_batch_exec(indexed.as_ref()).is_some(),
        shared || index == IndexType::IvfRq
    );

    let file = &ds.fragments().last().unwrap().files[0];
    let file_size = file.file_size_bytes.get().unwrap().get();
    let store = &ds.table_state.storage;
    let mut tail_bytes = Vec::new();
    for count in [1, 8, 32] {
        let queries = FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter_values((1..=count).flat_map(|i| [i as f32; 32])),
            32,
        )
        .unwrap();
        let mut scan = ds.scan();
        scan.nearest("vec", &queries, 4)
            .unwrap()
            .nprobes(1)
            .distance_range(Some(32.0), Some(128.0))
            .with_row_id()
            .project(&[ROW_ID])
            .unwrap();
        // Warm metadata before isolating reads of the appended file.
        scan.try_into_batch().await.unwrap();
        store.io_stats_incremental();
        let result = scan.try_into_batch().await.unwrap();
        let bytes = store
            .io_stats_incremental()
            .requests
            .iter()
            .filter(|req| req.path.as_ref().ends_with(&file.path))
            .map(|req| req.range.as_ref().map_or(file_size, |r| r.end - r.start))
            .sum::<u64>();
        tail_bytes.push(bytes);

        // Each query has exactly two equidistant in-range neighbors in the tail.
        let expected_ids: Vec<_> = (1..=count).flat_map(|i| [399 + i, 401 + i]).collect();
        assert_eq!(batch_row_ids(&result), expected_ids);
        assert_eq!(
            result[DIST_COL].as_primitive::<Float32Type>().values(),
            &vec![32.0; count as usize * 2]
        );
        let groups = (0..count as i32).flat_map(|i| [i, i]).collect::<Vec<_>>();
        assert_eq!(
            result[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
            &groups
        );
    }
    assert!(tail_bytes[0] > 0);
    assert_eq!(
        tail_bytes,
        vec![tail_bytes[0]; 3],
        "warm tail bytes at 1/8/32 queries"
    );

    // The range above selects only appended rows. Also require an indexed
    // winner and an appended winner in the same batch, outside the I/O sample.
    let values = (0..32)
        .map(|i| i as f32)
        .chain([1.0; 32])
        .collect::<Vec<_>>();
    let keys =
        FixedSizeListArray::try_new_from_values(Float32Array::from(values.clone()), 32).unwrap();
    let batch = ds
        .scan()
        .nearest("vec", &keys, 1)
        .unwrap()
        .nprobes(1)
        .project(&["i"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_batch_matches_single_queries(ds, &batch, &values, 1, true, None, Some(1)).await;
    let ids = batch["i"].as_primitive::<Int32Type>();
    assert!(ids.value(0) < 400);
    assert_eq!(ids.value(1), 401);
}

#[rstest]
#[case::default_scope(IndexType::IvfFlat, None, false)]
#[case::explicit_scope(IndexType::IvfFlat, None, true)]
#[case::refine_one(IndexType::IvfFlat, Some(1), false)]
#[case::overfetch(IndexType::IvfFlat, Some(2), true)]
#[case::pq(IndexType::IvfPq, None, false)]
#[case::sq(IndexType::IvfSq, None, false)]
#[tokio::test]
async fn test_batch_knn_indexed_merges_exact_tail_scores(
    #[case] index: IndexType,
    #[case] refine: Option<u32>,
    #[case] explicit_scope: bool,
) {
    let mut fixture = single_partition_fixture(index, false).await;
    fixture.append_new_data().await.unwrap();
    fixture.dataset.delete("i = 401").await.unwrap();
    let ds = &fixture.dataset;
    let keys = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..32).map(|i| i as f32).chain([1.0; 32])),
        32,
    )
    .unwrap();
    let configure = |key: &dyn Array| {
        let mut scan = ds.scan();
        scan.nearest("vec", key, 3)
            .unwrap()
            .nprobes(1)
            .filter("i IN (0, 80, 400, 401, 402)")
            .unwrap()
            .prefilter(true)
            .project(&["i", "vec"])
            .unwrap();
        if let Some(factor) = refine {
            scan.refine(factor);
        }
        if explicit_scope {
            scan.with_fragments(ds.fragments().to_vec());
        }
        scan
    };
    let scan = configure(&keys);
    let plan = scan.analyze_plan().await.unwrap();
    assert_eq!(plan.matches("LanceScan:").count(), 1, "{plan}");
    // The two queries share both indexed candidates (0 and 80).
    let refine_stats = plan
        .lines()
        .find(|line| line.contains("BatchRefine:"))
        .unwrap();
    assert!(refine_stats.contains("refine_read_batches=1,"), "{plan}");
    assert!(refine_stats.contains("refine_vectors_read=2,"), "{plan}");
    let physical = scan.create_plan().await.unwrap();
    let ann = find_ann_ivf_batch_exec(physical.as_ref()).expect("shared IVF probe");
    assert_eq!(ann.query().k, 3 * refine.unwrap_or(1) as usize);
    assert_eq!(ann.query().refine_factor, None);
    if matches!(index, IndexType::IvfPq | IndexType::IvfSq) {
        let mut parallel = configure(&keys);
        parallel.query_parallelism(2);
        let plan = parallel.explain_plan(false).await.unwrap();
        assert!(!plan.contains("ANNIvfBatch"), "{plan}");
        assert_eq!(plan.matches("LanceScan:").count(), 1, "{plan}");
    }
    let batch = scan.try_into_batch().await.unwrap();
    for query in 0..2 {
        let expected = configure(keys.value(query).as_ref())
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(expected.num_rows(), 3);
        let actual = batch.slice(query * 3, 3);
        assert_eq!(
            actual[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
            &[query as i32; 3]
        );
        for name in ["i", "vec", DIST_COL] {
            assert_eq!(
                actual[name].as_ref(),
                expected[name].as_ref(),
                "query {query}, column {name}"
            );
        }
    }
}

fn one_dimensional_vectors(values: &[f32]) -> FixedSizeListArray {
    FixedSizeListArray::try_new_from_values(Float32Array::from(values.to_vec()), 1).unwrap()
}

#[rstest]
#[case::row_addr(ROW_ADDR)]
#[case::created(ROW_CREATED_AT_VERSION)]
#[case::updated(ROW_LAST_UPDATED_AT_VERSION)]
#[tokio::test]
async fn test_knn_prefilter_tail_metadata(
    #[case] metadata_column: &str,
    #[values(false, true)] scalar_covers_tail: bool,
) {
    let reader = |ids: Vec<i32>, categories: Vec<i32>, values: &[f32]| {
        let batch = RecordBatch::try_from_iter([
            ("id", Arc::new(Int32Array::from(ids)) as ArrayRef),
            (
                "category",
                Arc::new(Int32Array::from(categories)) as ArrayRef,
            ),
            ("vec", Arc::new(one_dimensional_vectors(values)) as ArrayRef),
        ])
        .unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new([Ok(batch)], schema)
    };
    let mut dataset = Dataset::write(
        reader(vec![700, 701], vec![1, 0], &[4.0, 12.0]),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &index_with_centroids(IndexType::IvfFlat, &[4.0]),
            false,
        )
        .await
        .unwrap();
    let indexed = dataset.clone();
    let tail = || reader(vec![30, 31, 32], vec![1, 1, 1], &[0.0, 1.0, 2.0]);
    if scalar_covers_tail {
        dataset.append(tail(), None).await.unwrap();
    }
    dataset
        .create_index(
            &["category"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    if !scalar_covers_tail {
        dataset.append(tail(), None).await.unwrap();
    }
    // This fragment is uncovered by both indices and fails the metadata predicate.
    dataset
        .append(reader(vec![91], vec![1], &[0.5]), None)
        .await
        .unwrap();

    let fragments = dataset.fragments();
    let last_fragment_addr = u64::from(RowAddress::first_row(fragments[2].id as u32));
    let mut identity = dataset.scan();
    identity.filter("id = 32").unwrap();
    identity.with_row_id().with_row_address();
    let identity = identity.try_into_batch().await.unwrap();
    assert_eq!(batch_row_ids(&identity), [4]);
    assert_ne!(identity[ROW_ADDR].as_primitive::<UInt64Type>().value(0), 4);
    let metadata_limit = if metadata_column == ROW_ADDR {
        last_fragment_addr
    } else {
        dataset.version().version
    };
    let filter = format!("category = 1 AND {metadata_column} < {metadata_limit}");

    let make_scan = |dataset: &Dataset, query: &dyn Array| {
        let mut scan = dataset.scan();
        scan.nearest("vec", query, 2).unwrap();
        scan.prefilter(true)
            .nprobes(1)
            .with_row_id_prefilter(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
                0, 1, 4, 5,
            ])));
        scan.filter(&filter).unwrap();
        scan.project(&["id"]).unwrap();
        scan
    };
    let query = Float32Array::from(vec![0.0]);
    let indexed_result = make_scan(&indexed, &query).try_into_batch().await.unwrap();
    assert_eq!(
        indexed_result["id"].as_primitive::<Int32Type>().values(),
        &[700]
    );

    let mut flat = make_scan(&dataset, &query);
    flat.use_index(false);
    let flat_result = flat.try_into_batch().await.unwrap();
    assert_eq!(
        flat_result["id"].as_primitive::<Int32Type>().values(),
        &[32, 700]
    );

    let mixed = make_scan(&dataset, &query);
    let plan = mixed.explain_plan(false).await.unwrap();
    assert!(plan.contains("RowAddrMaskFilter"), "{plan}");
    assert_eq!(plan.contains("LanceScan:"), !scalar_covers_tail, "{plan}");
    assert!(plan.contains("ANNSubIndex"), "{plan}");
    let mixed_result = mixed.try_into_batch().await.unwrap();
    // Two closer tail rows pass the SQL predicate and are excluded by the logical mask.
    assert_eq!(
        mixed_result["id"].as_primitive::<Int32Type>().values(),
        &[32, 700]
    );
    assert_eq!(mixed_result.schema().fields().len(), 2);
    assert!(mixed_result.schema().field_with_name(DIST_COL).is_ok());

    let mut selected = make_scan(&dataset, &query);
    selected.with_fragments(vec![fragments[0].clone(), fragments[2].clone()]);
    let selected_result = selected.try_into_batch().await.unwrap();
    assert_eq!(
        selected_result["id"].as_primitive::<Int32Type>().values(),
        &[700]
    );

    let queries = one_dimensional_vectors(&[0.0, 5.0]);
    let batch_result = make_scan(&dataset, &queries)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        batch_result[QUERY_INDEX_COL]
            .as_primitive::<Int32Type>()
            .values(),
        &[0, 0, 1, 1]
    );
    assert_eq!(
        batch_result["id"].as_primitive::<Int32Type>().values(),
        &[32, 700, 700, 32]
    );
}

async fn mixed_ivf_dataset(
    indexed: &[f32],
    params: VectorIndexParams,
    appended: &[f32],
) -> Dataset {
    let reader = |xs: &[f32]| {
        let batch = RecordBatch::try_from_iter([(
            "vec",
            Arc::new(one_dimensional_vectors(xs)) as ArrayRef,
        )])
        .unwrap();
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema())
    };
    let mut ds = Dataset::write(reader(indexed), "memory://", None)
        .await
        .unwrap();
    ds.create_index(&["vec"], IndexType::Vector, None, &params, false)
        .await
        .unwrap();
    if !appended.is_empty() {
        ds.append(reader(appended), None).await.unwrap();
    }
    ds
}

fn index_with_centroids(index: IndexType, centroids: &[f32]) -> VectorIndexParams {
    let ivf = IvfBuildParams::try_with_centroids(
        centroids.len(),
        Arc::new(one_dimensional_vectors(centroids)),
    )
    .unwrap();
    match index {
        IndexType::IvfFlat => VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf),
        IndexType::IvfPq => {
            let codebook = Float32Array::from_iter_values((0..256).map(|i| i as f32 + 0.5));
            let pq = PQBuildParams::with_codebook(1, 8, Arc::new(codebook));
            VectorIndexParams::with_ivf_pq_params(MetricType::L2, ivf, pq)
        }
        IndexType::IvfSq => {
            VectorIndexParams::with_ivf_sq_params(MetricType::L2, ivf, SQBuildParams::default())
        }
        _ => unreachable!(),
    }
}

#[rstest]
#[case::shared_ann(1)]
#[case::per_query_ann(2)]
#[tokio::test]
async fn test_batch_knn_mixed_large_k_with_few_rows(#[case] nprobes: usize) {
    let ds = mixed_ivf_dataset(
        &[0.5, 1.5],
        index_with_centroids(IndexType::IvfPq, &[0.0]),
        &[2.5, 3.5],
    )
    .await;
    let keys = one_dimensional_vectors(&[0.5, 3.5]);
    // Reserving even one u64 per requested hit would overflow a Vec.
    let k = (isize::MAX as usize / std::mem::size_of::<u64>()) + 1;
    let mut scan = ds.scan();
    scan.nearest("vec", &keys, k)
        .unwrap()
        .nprobes(nprobes)
        .refine(2);
    let plan = scan.create_plan().await.unwrap();
    assert_eq!(
        find_ann_ivf_batch_exec(plan.as_ref()).is_some(),
        nprobes == 1
    );
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(
        batch[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
        &[0, 0, 0, 0, 1, 1, 1, 1]
    );
    assert_eq!(
        batch[DIST_COL].as_primitive::<Float32Type>().values(),
        &[0., 1., 4., 9., 0., 1., 4., 9.]
    );
}

async fn execute_with_partition_pool(
    root: &dyn ExecutionPlan,
    pool: Arc<dyn MemoryPool>,
) -> (RecordBatch, usize) {
    let pool = Arc::new(PeakRecordingPool::new(pool));
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool.clone())
        .build_arc()
        .unwrap();
    let config = SessionConfig::new().with_target_partitions(4);
    let context = SessionContext::new_with_config_rt(config, runtime).task_ctx();
    let batches = root
        .execute(0, context)
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(pool.reserved(), 0);
    (
        concat_batches(&root.schema(), &batches).unwrap(),
        pool.peak_reserved(),
    )
}

#[rstest]
#[case::pq(IndexType::IvfPq, false)]
#[case::sq(IndexType::IvfSq, false)]
#[case::sq_quantized_refinement(IndexType::IvfSq, true)]
#[tokio::test]
// The colocation override in the builder tests can change the load estimates.
#[serial_test::serial]
async fn test_batch_knn_partition_memory(
    #[case] index: IndexType,
    #[case] is_quantized_refinement: bool,
) {
    let centroids = [0., 100., 200.];
    let ds = mixed_ivf_dataset(
        &[0.5, 1.5, 100.5, 101.5, 200.5, 201.5],
        index_with_centroids(index, &centroids),
        // An unindexed tail sends quantized refinement down the per-query path.
        if is_quantized_refinement {
            &[]
        } else {
            &[300.]
        },
    )
    .await;
    let keys = one_dimensional_vectors(&[0.5, 100.5, 200.5, 0.5]);
    let mut scan = ds.scan();
    scan.nearest("vec", &keys, 1).unwrap().nprobes(1);
    if is_quantized_refinement {
        scan.quantized_refine(4);
    }
    let plan = scan.create_plan().await.unwrap();
    let ann = find_ann_ivf_batch_exec(plan.as_ref()).expect("shared IVF probe");
    let segment = ds
        .open_vector_index("vec", &ann.indices()[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut largest = 0;
    for id in 0..centroids.len() {
        let bytes = segment.ivf_partition_load_bytes(id).await.unwrap().unwrap();
        largest = largest.max(bytes as usize);
    }
    assert!(largest > 0);

    // Isolate the ANN node from the merge and refine allocations. An exhausted
    // pool admits one cold partition for progress, even if several keys need it.
    let (batch, peak) = execute_with_partition_pool(ann, Arc::new(GreedyMemoryPool::new(0))).await;
    assert_eq!(batch_row_ids(&batch), [0, 2, 4, 0]);
    let metrics = ann.metrics().unwrap();
    let count = |name| metrics.sum_by_name(name).map(|value| value.as_usize());
    assert_eq!(count("partitions_searched"), Some(3));
    assert_eq!(
        count("quantized_shared_chunks"),
        is_quantized_refinement.then_some(1)
    );
    assert_eq!(peak, largest);
}

#[rstest]
#[case::shared(false)]
#[case::with_exact_refinement(true)]
#[tokio::test]
async fn test_batch_knn_cold_and_cached_partition_admission(
    #[case] with_refiner: bool,
    #[values(false, true)] reports_residency: bool,
) {
    let centroids = [0., 100., 200., 250.];
    let mut ds = mixed_ivf_dataset(
        &[0.5, 1.5, 100.5, 101.5, 200.5, 201.5, 250.5, 251.5],
        index_with_centroids(IndexType::IvfSq, &centroids),
        &[],
    )
    .await;
    let mut cache = SerializingCacheBackend::new();
    if !reports_residency {
        cache = cache.without_residency();
    }
    let cache = Arc::new(cache);
    ds.index_cache = Arc::new(DSIndexCache(LanceCache::with_backend(cache.clone())));

    let keys = one_dimensional_vectors(&[0.5, 100.5, 200.5, 250.5]);
    let mut scan = ds.scan();
    scan.nearest("vec", &keys, 1)
        .unwrap()
        .nprobes(1)
        .quantized_refine(4)
        .with_row_id();
    if with_refiner {
        // Projecting the vector makes SQ eligible for independent refinement.
        scan.refine(1).project(&["vec"]).unwrap();
    }
    let mut results = Vec::with_capacity(2);
    for is_warm in [false, true] {
        if is_warm {
            // Leave only the refinement results warm. Resident partitions
            // could hide a reservation made before the result lookup.
            let sq = PartitionEntry::<FlatIndex, ScalarQuantizer>::TYPE_ID;
            assert_eq!(cache.serialized_insert_count(sq).await, centroids.len());
            cache.clear_serialized_entries().await;
        }
        let plan = scan.create_plan().await.unwrap();
        let ann = find_ann_ivf_batch_exec(plan.as_ref()).expect("shared IVF probe");
        let pool = Arc::new(SearchedAtAdmission {
            inner: GreedyMemoryPool::new(0),
            plan: plan.clone(),
            searched: Mutex::default(),
        });
        let (batch, peak) = execute_with_partition_pool(plan.as_ref(), pool.clone()).await;
        results.push(batch);
        let count = |name| ann.metrics().unwrap().sum_by_name(name).unwrap().as_usize();
        assert_eq!(
            count("quantized_independent_chunks") > 0,
            with_refiner && get_num_compute_intensive_cpus() > 1
        );
        assert_eq!(count("partitions_searched"), centroids.len());
        if is_warm {
            assert_eq!(count("quantized_vector_partitions_loaded"), 0);
            assert_eq!(peak, 0);
        } else {
            assert_eq!(count("quantized_vector_partitions_loaded"), centroids.len());
            // Only earlier admissions should count as searched at each grant.
            assert_eq!(*pool.searched.lock().unwrap(), [0, 1, 2, 3]);
        }
    }
    let activity = refinement_cache_activity(&ds).await;
    assert_eq!(activity.hits, 4);
    assert_eq!(activity.misses, 4);
    assert_eq!(batch_row_ids(&results[0]), [0, 2, 4, 6]);
    assert_eq!(results[0], results[1]);
}

/// Force each cold IVF partition to use the progress exception so `grow`
/// observes the search counter at every admission.
#[derive(Debug)]
struct SearchedAtAdmission {
    inner: GreedyMemoryPool,
    plan: Arc<dyn ExecutionPlan>,
    searched: Mutex<Vec<usize>>,
}

impl std::fmt::Display for SearchedAtAdmission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl MemoryPool for SearchedAtAdmission {
    fn name(&self) -> &str {
        "searched at admission"
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.inner.grow(reservation, additional);
        if reservation.consumer().name() == "IVF partition search" {
            let ann = find_ann_ivf_batch_exec(self.plan.as_ref()).unwrap();
            let searched = ann.metrics().unwrap().sum_by_name("partitions_searched");
            self.searched
                .lock()
                .unwrap()
                .push(searched.map_or(0, |count| count.as_usize()));
        }
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.inner.shrink(reservation, shrink);
    }

    fn try_grow(
        &self,
        reservation: &MemoryReservation,
        additional: usize,
    ) -> datafusion::error::Result<()> {
        if reservation.consumer().name() == "IVF partition search" {
            self.inner.try_grow(reservation, additional)
        } else {
            self.inner.grow(reservation, additional);
            Ok(())
        }
    }

    fn reserved(&self) -> usize {
        self.inner.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.inner.memory_limit()
    }
}

#[rstest]
#[case::pq(IndexType::IvfPq)]
#[case::sq(IndexType::IvfSq)]
#[tokio::test]
async fn test_batch_knn_mixed_refine_recovers_second_candidate(#[case] index: IndexType) {
    // SQ bounds [0, 255] and PQ codewords at half-integers give both
    // quantizers unit bins. Each query is closer to a row in the adjacent
    // bin than to the one in its own bin, with no ties in either ranking.
    let params = index_with_centroids(index, &[0.0]);
    let ds = mixed_ivf_dataset(
        &[0.0, 10.125, 11.125, 41.875, 42.875, 255.0],
        params,
        &[100.0],
    )
    .await;
    let keys = one_dimensional_vectors(&[10.875, 42.125]);
    let scan = |key: &dyn Array, factor| {
        let mut scan = ds.scan();
        scan.nearest("vec", key, 1)
            .unwrap()
            .nprobes(1)
            .refine(factor)
            .with_fragments(ds.fragments().to_vec())
            .with_row_id()
            .project(&[ROW_ID])
            .unwrap();
        scan
    };
    let narrow = scan(&keys, 1).try_into_batch().await.unwrap();
    assert_eq!(batch_row_ids(&narrow), [1, 4]);
    let refined = scan(&keys, 2);
    let plan = refined.explain_plan(false).await.unwrap();
    assert!(plan.contains("ANNIvfBatch"), "{plan}");
    let batch = refined.try_into_batch().await.unwrap();
    assert_eq!(batch_row_ids(&batch), [2, 3]);
    assert_eq!(
        batch[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
        &[0, 1]
    );
    for i in 0..keys.len() {
        let single = scan(keys.value(i).as_ref(), 2)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            batch_ids_and_dist_bits(&batch.slice(i, 1)),
            batch_ids_and_dist_bits(&single)
        );
    }
}

#[tokio::test]
async fn test_batch_knn_mixed_postfilter_preserves_probe_order() {
    // The origin is equidistant from the two rows but probes centroid 1 first.
    let ds = mixed_ivf_dataset(
        &[-1.0, 1.0],
        index_with_centroids(IndexType::IvfFlat, &[-2.0, 0.75]),
        &[9.0],
    )
    .await;
    let keys = one_dimensional_vectors(&[0.0, 0.0, 9.0]);
    let scan = |key: &dyn Array| {
        let mut scan = ds.scan();
        scan.nearest("vec", key, 1)
            .unwrap()
            .nprobes(2)
            .with_row_id()
            .project(&[ROW_ID])
            .unwrap();
        scan
    };
    let winner = scan(keys.value(0).as_ref()).try_into_batch().await.unwrap();
    let row_id = batch_row_ids(&winner)[0];
    let mut batch = scan(&keys);
    batch
        .filter(&format!("_rowid = {row_id}"))
        .unwrap()
        .prefilter(false);
    let plan = batch.explain_plan(false).await.unwrap();
    assert_eq!(plan.matches("LanceScan:").count(), 1, "{plan}");
    let result = batch.try_into_batch().await.unwrap();
    // The third query's tail winner is filtered out without backfilling.
    assert_eq!(batch_row_ids(&result), vec![row_id, row_id]);
    assert_eq!(
        result[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
        &[0, 1]
    );
}

#[rstest]
#[case::bounded(1, Some(4), 1, 2, Some(3))]
#[case::unbounded(1, None, 1, 2, Some(3))]
#[case::capped(1, Some(2), 1, 4, Some(4))]
#[case::parallel(1, Some(4), 2, 2, None)]
#[case::late_only(0, Some(4), 1, 2, None)]
#[tokio::test]
async fn test_batch_knn_mixed_adaptive_probes(
    #[case] minimum: usize,
    #[case] maximum: Option<usize>,
    #[case] parallelism: i32,
    #[case] k: usize,
    #[case] expected_probes: Option<usize>,
) {
    // Query 0 needs a second partition for k=2. Query 10 finds two rows in its first.
    let ds = mixed_ivf_dataset(
        &[0.0, 10.0, 11.0, 20.0, 30.0],
        index_with_centroids(IndexType::IvfFlat, &[0.0, 10.0, 20.0, 30.0]),
        &[0.25],
    )
    .await;

    let scan = |key: &dyn Array| {
        let mut scan = ds.scan();
        scan.nearest("vec", key, k)
            .unwrap()
            .minimum_nprobes(minimum)
            .search_effort(0.0)
            .unwrap()
            .query_parallelism(parallelism)
            .with_row_id()
            .project(&[ROW_ID])
            .unwrap();
        if let Some(maximum) = maximum {
            scan.maximum_nprobes(maximum);
        }
        scan
    };
    let keys = one_dimensional_vectors(&[0.0, 10.0]);
    let mut batch = scan(&keys);
    let plan = batch.explain_plan(false).await.unwrap();
    assert_eq!(plan.matches("LanceScan:").count(), 1, "{plan}");
    let counts = Arc::new(Mutex::new(ExecutionSummaryCounts::default()));
    let capture = counts.clone();
    batch.scan_stats_callback(Arc::new(move |s| *capture.lock().unwrap() = s.clone()));
    let result = batch.try_into_batch().await.unwrap();
    if let Some(probes) = expected_probes {
        assert_eq!(
            counts.lock().unwrap().all_counts["partitions_searched"],
            probes
        );
    }
    for i in 0..keys.len() {
        let expected = scan(keys.value(i).as_ref()).try_into_batch().await.unwrap();
        let groups = result[QUERY_INDEX_COL].as_primitive::<Int32Type>();
        let mask = BooleanArray::from_iter(groups.iter().map(|v| v.map(|g| g == i as i32)));
        let actual = arrow::compute::filter_record_batch(&result, &mask).unwrap();
        assert_eq!(
            batch_ids_and_dist_bits(&actual),
            batch_ids_and_dist_bits(&expected)
        );
    }
}

/// End-to-end contract: equal-distance neighbors come back in a canonical,
/// deterministic order — ascending row id within a distance tie — and the
/// shared-scan batch path returns exactly what repeated single-query search
/// does. A single-partition exact (IVF_FLAT) index queried with a vector that
/// matches a row duplicated once per fragment yields five neighbors tied at
/// distance 0; `k = 5` returns all of them, so their order is fixed solely by
/// the tie-break, which orders ties by ascending row id (here ascending `i`,
/// since the data is written in `i` order).
///
/// This pins the user-visible ordering guarantee; it does not isolate a
/// single internal sort. The final `(distance, row_id)` order is enforced by
/// the downstream consumer, and the stable partition scan order in
/// `search_partitions_batch` only changes *which* tied row survives when a tie
/// is truncated across partitions — which this single-partition,
/// all-ties-fit-within-`k` case deliberately does not exercise.
#[rstest]
#[tokio::test]
async fn test_batch_knn_indexed_orders_ties_by_row_id(#[values(false, true)] stable_row_ids: bool) {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, stable_row_ids)
        .await
        .unwrap();
    // Single partition + exact (flat) storage: distances are exact, so the
    // vectors duplicated across fragments tie at distance 0, and both the
    // batch and single-query paths scan the one partition. That isolates the
    // tie-break as the only thing determining the emitted order.
    let params = VectorIndexParams::ivf_flat(1, MetricType::L2);
    test_ds
        .dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
    let dataset = &test_ds.dataset;

    let (queries, query_values) = batch_knn_two_queries();
    // Each query exactly matches a vector that appears once per 80-row
    // fragment (5 copies), all at distance 0. `k = 5` returns every tied
    // copy, so no truncation can hide the ordering.
    let k = 5;
    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    scan.minimum_nprobes(1).maximum_nprobes(1);
    scan.project(&["i"]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNIvfBatch"),
        "single-partition IVF batch KNN should use the shared-scan batch node, got:\n{}",
        plan
    );

    let batch = scan.try_into_batch().await.unwrap();
    // The batch node must return the same rows/distances as issuing each
    // query on its own against the index.
    assert_batch_matches_single_queries(dataset, &batch, &query_values, k, true, None, Some(1))
        .await;

    // Query 0 matches vector index 1, stored at i = 1, 81, 161, 241, 321
    // (once per fragment). All tie at distance 0, so the canonical
    // (distance, row_id) order surfaces them by ascending row id, which here
    // is ascending `i`.
    let query_indices = batch[QUERY_INDEX_COL].as_primitive::<Int32Type>();
    let q0 = arrow::compute::filter_record_batch(
        &batch,
        &BooleanArray::from_iter(query_indices.iter().map(|value| Some(value == Some(0)))),
    )
    .unwrap();
    assert_eq!(
        q0["i"].as_primitive::<Int32Type>().values(),
        &[1, 81, 161, 241, 321]
    );
    let q0_dists = q0[DIST_COL].as_primitive::<Float32Type>();
    assert!(
        q0_dists
            .values()
            .iter()
            .all(|dist| *dist == q0_dists.value(0)),
        "the five duplicated neighbors must be genuine ties, got distances {:?}",
        q0_dists.values()
    );
}

/// The batch ANN stage must translate the exact cosine range to the SQ
/// index's L2 scale before collecting refinement candidates.
#[tokio::test]
async fn test_batch_refined_knn_scales_cosine_range_for_ann_stage() {
    use lance_linalg::distance::cosine_distance;

    const DIM: usize = 16;
    const ROWS: usize = 512;
    let mut seed: u64 = 42;
    let values: Vec<f32> = (0..ROWS * DIM)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        })
        .collect();
    let query_values = values[..2 * DIM].to_vec();
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        DIM as i32,
    )
    .unwrap();
    let rows = values.as_chunks::<DIM>().0;
    let exact = query_values
        .as_chunks::<DIM>()
        .0
        .iter()
        .map(|query| {
            let mut distances = rows
                .iter()
                .map(|row| cosine_distance(query, row))
                .collect::<Vec<_>>();
            distances.sort_by(f32::total_cmp);
            distances
        })
        .collect::<Vec<_>>();
    // Make the unscaled ANN range exclude every exact in-range candidate.
    let lower = exact
        .iter()
        .map(|distances| distances[20])
        .fold(f32::NEG_INFINITY, f32::max);
    let upper = exact
        .iter()
        .map(|distances| distances[60])
        .fold(f32::INFINITY, f32::min)
        .min(2.0 * lower);
    assert!(upper > lower);

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                DIM as i32,
            ),
            false,
        ),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..ROWS as i32)),
            Arc::new(
                FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
                    .unwrap(),
            ),
        ],
    )
    .unwrap();
    let tmp = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &tmp,
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::with_ivf_sq_params(
                DistanceType::Cosine,
                IvfBuildParams::new(1),
                SQBuildParams::default(),
            ),
            true,
        )
        .await
        .unwrap();

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, 5)
        .unwrap()
        .minimum_nprobes(1)
        .maximum_nprobes(1)
        .refine(10)
        .distance_range(Some(lower), Some(upper))
        .project(&["id"])
        .unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ANNIvfBatch"), "{plan}");
    assert!(plan.contains("BatchRefine"), "{plan}");
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 10);
    for query_index in 0..2 {
        let query =
            Float32Array::from(query_values[query_index * DIM..(query_index + 1) * DIM].to_vec());
        let single = dataset
            .scan()
            .nearest("vec", &query, 5)
            .unwrap()
            .minimum_nprobes(1)
            .maximum_nprobes(1)
            .refine(10)
            .distance_range(Some(lower), Some(upper))
            .project(&["id"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(single.num_rows(), 5);
        let mask = BooleanArray::from_iter(
            batch[QUERY_INDEX_COL]
                .as_primitive::<Int32Type>()
                .iter()
                .map(|value| value.map(|value| value == query_index as i32)),
        );
        let actual = arrow::compute::filter_record_batch(&batch, &mask).unwrap();
        assert_eq!(actual["id"].as_ref(), single["id"].as_ref());
        assert_eq!(actual[DIST_COL].as_ref(), single[DIST_COL].as_ref());
    }
}

#[rstest]
#[case::factor_one(1, true, MetricType::L2, "none")]
#[case::shared(2, true, MetricType::L2, "none")]
#[case::cosine(2, true, MetricType::Cosine, "none")]
#[case::dot(2, true, MetricType::Dot, "none")]
#[case::adaptive(2, false, MetricType::L2, "none")]
#[case::adaptive_factor_one(1, false, MetricType::L2, "none")]
#[case::adaptive_prefilter(1, false, MetricType::L2, "prefilter")]
#[case::prefilter(2, true, MetricType::L2, "prefilter")]
#[case::postfilter(2, true, MetricType::L2, "postfilter")]
#[case::empty(2, true, MetricType::L2, "empty")]
#[case::deleted(2, true, MetricType::L2, "deleted")]
#[case::bounded(2, true, MetricType::L2, "bounded")]
#[tokio::test]
async fn test_batch_knn_indexed_refine(
    #[case] factor: u32,
    #[case] fixed_probes: bool,
    #[case] metric: MetricType,
    #[case] scenario: &str,
) {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    test_ds.make_vector_index_with_metric(metric).await.unwrap();
    if scenario == "deleted" {
        test_ds.dataset.delete("i % 2 = 0").await.unwrap();
    }
    let dataset = &test_ds.dataset;
    let (queries, query_values) = batch_knn_two_queries();
    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, 10).unwrap();
    scan.refine(factor).project(&["i", "vec"]).unwrap();
    if fixed_probes {
        scan.nprobes(2);
    }
    // Vectors repeat every 80 rows. Across the wrap, the adaptive case has
    // seven near vectors and five far ones, all distinct, for a top ten.
    let filter = if !fixed_probes && scenario == "prefilter" {
        "i BETWEEN 155 AND 166"
    } else {
        "i > 100"
    };
    match scenario {
        "prefilter" | "postfilter" => {
            scan.filter(filter)
                .unwrap()
                .prefilter(scenario == "prefilter");
        }
        "empty" => {
            scan.filter("i < 0").unwrap().prefilter(true);
        }
        "bounded" => {
            scan.distance_range(Some(1.0), Some(1_000_000.0));
        }
        _ => {}
    }
    let plan = scan.explain_plan(false).await.unwrap();
    let shared = fixed_probes || factor == 1;
    assert_eq!(plan.contains("BatchRefine"), shared, "{plan}");
    assert_eq!(plan.contains("ANNIvfBatch"), shared, "{plan}");
    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    for query_index in 0..2 {
        let key =
            Float32Array::from(query_values[query_index * 32..(query_index + 1) * 32].to_vec());
        let mut single = dataset.scan();
        single.nearest("vec", &key, 10).unwrap();
        single.refine(factor).project(&["i", "vec"]).unwrap();
        if fixed_probes {
            single.nprobes(2);
        }
        match scenario {
            "prefilter" | "postfilter" => {
                single
                    .filter(filter)
                    .unwrap()
                    .prefilter(scenario == "prefilter");
            }
            "empty" => {
                single.filter("i < 0").unwrap().prefilter(true);
            }
            "bounded" => {
                single.distance_range(Some(1.0), Some(1_000_000.0));
            }
            _ => {}
        }
        let single = single.try_into_batch().await.unwrap();
        let mask = BooleanArray::from_iter(
            batch[QUERY_INDEX_COL]
                .as_primitive::<Int32Type>()
                .iter()
                .map(|value| value.map(|value| value == query_index as i32)),
        );
        let actual = arrow::compute::filter_record_batch(&batch, &mask).unwrap();
        assert_eq!(actual["i"].as_ref(), single["i"].as_ref());
        assert_eq!(actual["vec"].as_ref(), single["vec"].as_ref());
        assert_eq!(actual[DIST_COL].as_ref(), single[DIST_COL].as_ref());
        if !fixed_probes && scenario == "prefilter" {
            let mut ids = actual["i"].as_primitive::<Int32Type>().values().to_vec();
            ids.sort_unstable();
            assert_eq!(ids, [155, 156, 157, 160, 161, 162, 163, 164, 165, 166]);
        }
        if scenario != "none" {
            continue;
        }
        let exact = dataset
            .scan()
            .nearest("vec", &key, 10)
            .unwrap()
            .use_index(false)
            .distance_metric(metric)
            .project(&["i"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let expected_ids = exact["i"].as_primitive::<Int32Type>();
        let hits = actual["i"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .filter(|id| expected_ids.values().contains(id))
            .count();
        assert!(
            hits as f32 / 10.0 >= 0.5,
            "recall={hits}/10, metric={metric:?}"
        );
    }
}

#[rstest]
#[case::fixed(true)]
#[case::adaptive(false)]
#[tokio::test]
async fn test_batch_knn_indexed_refine_zero(#[case] fixed_probes: bool) {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();
    let (queries, _) = batch_knn_two_queries();
    let mut scan = test_ds.dataset.scan();
    scan.nearest("vec", &queries, 2).unwrap().refine(0);
    if fixed_probes {
        scan.nprobes(2);
    }
    let error = scan.try_into_batch().await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("Refine factor cannot be zero"));
}

/// Adaptive nprobes (no `nprobes()` call) uses the shared-scan batch node,
/// which applies the same probe budget as the single-query path.
#[tokio::test]
async fn test_batch_knn_indexed_adaptive_nprobes() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();
    let dataset = &test_ds.dataset;
    let (queries, query_values) = batch_knn_two_queries();
    let k = 2;

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    // No nprobes() call: adaptive (minimum_nprobes=1, maximum_nprobes=None).
    scan.project(&["i"]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNIvfBatch"),
        "adaptive nprobes should use the shared-scan batch node, got:\n{plan}"
    );

    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    assert_batch_matches_single_queries(dataset, &batch, &query_values, k, true, None, None).await;
}

/// `nprobes(0)` is not rejected by the query builder, so both probe bounds
/// become zero. The single-query
/// path then probes nothing and returns an empty result, whereas the batch
/// node would clamp `nprobes` up to one partition — a silent divergence. The
/// scanner must fall back so the per-query loop defines the semantics of
/// `nprobes(0)`, and the grouped batch result must equal repeated single-query
/// search (both empty here).
#[tokio::test]
async fn test_batch_knn_indexed_zero_nprobes_falls_back() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();
    let dataset = &test_ds.dataset;
    let (queries, query_values) = batch_knn_two_queries();
    let k = 2;

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    scan.nprobes(0);
    scan.project(&["i"]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        !plan.contains("ANNIvfBatch"),
        "nprobes(0) must not use the shared-scan batch node (which would clamp \
         to one partition), got:\n{plan}"
    );
    assert!(
        plan.contains("ANNSubIndex"),
        "nprobes(0) batch search should fall back to the per-query indexed loop, got:\n{plan}"
    );

    // The fallback runs the real single-query path per query, so the grouped
    // batch result must match issuing each query on its own with nprobes(0).
    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    let query_count = query_values.len() / 32;
    for query_index in 0..query_count {
        let query =
            Float32Array::from(query_values[query_index * 32..(query_index + 1) * 32].to_vec());
        let mut single_scan = dataset.scan();
        single_scan.nearest("vec", &query, k).unwrap();
        single_scan.nprobes(0);
        single_scan.project(&["i"]).unwrap();
        let single = single_scan.try_into_batch().await.unwrap();

        let query_indices = batch[QUERY_INDEX_COL].as_primitive::<Int32Type>();
        let mask = BooleanArray::from_iter(
            query_indices
                .iter()
                .map(|value| value.map(|value| value == query_index as i32)),
        );
        let batch_slice = arrow::compute::filter_record_batch(&batch, &mask).unwrap();
        assert_eq!(
            batch_slice["i"].as_primitive::<Int32Type>().values(),
            single["i"].as_primitive::<Int32Type>().values(),
            "nprobes(0) query {query_index}: batch rows must match single-query rows"
        );
    }
}

/// A caller-supplied external row-address mask (`with_row_id_prefilter`) is
/// applied per query on the single-query prefilter path (`with_external_mask`)
/// but is not carried by the shared batch scan. An otherwise batch-eligible
/// query must therefore fall back to the per-query loop when a mask is present,
/// and every returned row must honor the mask — otherwise the batch path would
/// silently return masked-out rows.
#[rstest]
#[tokio::test]
async fn test_batch_knn_indexed_external_mask_falls_back(#[values(false, true)] refine: bool) {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();
    let dataset = &test_ds.dataset;
    let (queries, _query_values) = batch_knn_two_queries();
    let k = 15;

    // Same query shape as `test_batch_knn_indexed`: without a mask it is
    // batch-eligible, so the mask is the only thing that forces the fallback.
    let mut unmasked = dataset.scan();
    unmasked.nearest("vec", &queries, k).unwrap();
    unmasked.minimum_nprobes(2).maximum_nprobes(2);
    unmasked.project(&["i"]).unwrap();
    let unmasked_plan = unmasked.explain_plan(false).await.unwrap();
    assert!(
        unmasked_plan.contains("ANNIvfBatch"),
        "without a mask this query should use the shared-scan batch node, got:\n{unmasked_plan}"
    );

    // Build an allowlist from the dataset's row addresses (freshly created
    // single fragment, so _rowid == row address).
    let mut scan = dataset.scan();
    scan.with_row_id();
    let all_ids = batch_row_ids(&scan.try_into_batch().await.unwrap());
    let allow: Vec<u64> = all_ids.iter().copied().step_by(2).collect();
    let allow_set: BTreeSet<u64> = allow.iter().copied().collect();

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    scan.minimum_nprobes(2).maximum_nprobes(2);
    if refine {
        scan.refine(2);
    }
    scan.with_row_id_prefilter(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
        allow.iter().copied(),
    )));
    scan.with_row_id();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        !plan.contains("ANNIvfBatch"),
        "an external row mask must not use the shared-scan batch node, which \
         does not carry the mask, got:\n{plan}"
    );
    assert!(
        plan.contains("ANNSubIndex"),
        "a masked batch query should fall back to the per-query indexed loop, got:\n{plan}"
    );

    // The fallback must honor the mask: every returned row is in the allowlist.
    let got = batch_row_ids(&scan.try_into_batch().await.unwrap());
    assert!(
        !got.is_empty(),
        "masked batch KNN should still return allowed rows"
    );
    for id in got {
        assert!(
            allow_set.contains(&id),
            "returned _rowid {id} not in allowlist"
        );
    }
}

/// The selected segment only covers fragment 0. Fragment 1 must still
/// participate in the shared flat scan even though an unselected segment
/// covers it in the same logical index.
#[rstest]
#[tokio::test]
async fn test_batch_knn_indexed_partial_segment_selection_shares_tail(
    #[values(false, true)] refine: bool,
) {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    // One segment per fragment: segment_ids[0] covers fragment 0 (i=0..200),
    // segment_ids[1] covers fragment 1 (i=200..400).
    let segment_ids = test_ds.make_segmented_vector_index().await.unwrap();
    let dataset = &test_ds.dataset;
    let fragments = dataset.fragments();
    assert_eq!(fragments.len(), 2, "base dataset should have two fragments");

    let (queries, _query_values) = batch_knn_two_queries();
    // k covers every row in both requested fragments (200 each), so a
    // complete search returns 400 rows per query.
    let k = 400;

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    scan.minimum_nprobes(2).maximum_nprobes(2);
    if refine {
        scan.refine(2);
    }
    // Request both indexed fragments but select only the segment covering
    // fragment 0; fragment 1 is covered only by the unselected segment.
    scan.with_fragments(vec![fragments[0].clone(), fragments[1].clone()]);
    scan.with_index_segments(vec![segment_ids[0]]).unwrap();
    scan.project(&["i"]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert_eq!(
        plan.matches("KNNVectorDistance: queries=2").count(),
        1,
        "{plan}"
    );

    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    assert_eq!(
        batch.num_rows(),
        2 * k,
        "each query must return all 400 rows across both requested fragments"
    );
    let query_indices = batch[QUERY_INDEX_COL].as_primitive::<Int32Type>();
    for query_index in 0..2 {
        let rows_for_query = query_indices
            .iter()
            .filter(|value| *value == Some(query_index))
            .count();
        assert_eq!(
            rows_for_query, k,
            "query_index {query_index} must cover both fragments (got {rows_for_query})"
        );
    }
    // Fragment 0 (i in 0..200) comes from the selected segment; fragment 1
    // (i in 200..400) must appear via the flat fallback.
    let i_array = batch["i"].as_primitive::<Int32Type>();
    assert!(
        i_array
            .iter()
            .any(|v| v.is_some_and(|val| (0..200).contains(&val)))
            && i_array
                .iter()
                .any(|v| v.is_some_and(|val| (200..400).contains(&val))),
        "results must include rows from both the selected segment and the flat-fallback fragment"
    );
}

/// A wide batch probes more distinct partitions than one streaming chunk holds
/// (`STREAMING_SEARCH_BATCH_SIZE` = 16), so `search_partitions_batch` scores
/// them in several `spawn_cpu` dispatches, threading the per-query top-k heaps
/// across chunk boundaries. The small indexes in the other tests fit in a
/// single chunk and never exercise that seam; here an exact (flat) index with
/// more partitions than the chunk size, probed in full, pins the multi-chunk
/// path to repeated single-query search.
#[tokio::test]
async fn test_batch_knn_indexed_streams_multiple_chunks() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    // More partitions than one streaming chunk so scoring spans multiple
    // chunks; exact (flat) storage with every partition probed keeps the batch
    // result an exact match for single-query search.
    let num_partitions = 20;
    let params = VectorIndexParams::ivf_flat(num_partitions, MetricType::L2);
    test_ds
        .dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
    let dataset = &test_ds.dataset;

    // Guard the premise of this test: `nprobes(num_partitions)` probes every
    // partition, so the batch spans multiple streaming chunks only if the
    // partition count exceeds the chunk size. If the default chunk size is
    // ever raised past `num_partitions`, fail loudly here rather than let the
    // test silently collapse to a single chunk and stop covering the seam.
    let chunk_size = *crate::index::vector::ivf::v2::STREAMING_SEARCH_BATCH_SIZE;
    assert!(
        num_partitions > chunk_size,
        "test needs more partitions ({num_partitions}) than the streaming chunk size \
         ({chunk_size}) to span multiple chunks",
    );

    let (queries, query_values) = batch_knn_two_queries();
    let k = 2;
    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    // Probe every partition so both paths are exact regardless of centroid
    // proximity, and so the batch spans multiple streaming chunks.
    scan.minimum_nprobes(num_partitions)
        .maximum_nprobes(num_partitions);
    scan.project(&["i"]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNIvfBatch"),
        "wide IVF batch KNN should use the shared-scan batch node, got:\n{plan}"
    );

    let batch = scan.try_into_batch().await.unwrap();
    assert_batch_matches_single_queries(
        dataset,
        &batch,
        &query_values,
        k,
        true,
        None,
        Some(num_partitions),
    )
    .await;
}

/// IVF_HNSW is an unsupported index type for the shared-scan batch path (its
/// graph sub-index has no global top-k heap), so batch search must fall back
/// to the per-query indexed loop and still produce correct grouped results.
#[tokio::test]
async fn test_batch_knn_indexed_hnsw_falls_back() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    test_ds.make_ivf_hnsw_index().await.unwrap();
    let dataset = &test_ds.dataset;
    let (queries, query_values) = batch_knn_two_queries();
    let k = 2;

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    scan.minimum_nprobes(2).maximum_nprobes(2);
    scan.project(&["i"]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        !plan.contains("ANNIvfBatch"),
        "HNSW batch search must not use the shared-scan batch node, got:\n{}",
        plan
    );
    assert!(
        plan.contains("ANNSubIndex"),
        "HNSW batch search should fall back to the per-query indexed loop, got:\n{}",
        plan
    );

    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    assert_batch_matches_single_queries(dataset, &batch, &query_values, k, true, None, Some(2))
        .await;
}

/// Regression test for cosine batch search: each query vector must be
/// normalized independently. The two queries below have very different
/// magnitudes, so normalizing the concatenated batch key by a single global
/// norm (the bug) would scale them unequally and diverge from per-query
/// single search.
#[tokio::test]
async fn test_batch_knn_indexed_cosine_normalizes_per_query() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    test_ds
        .make_vector_index_with_metric(MetricType::Cosine)
        .await
        .unwrap();
    let dataset = &test_ds.dataset;

    // q0: small-magnitude constant direction; q1: large-magnitude ramp.
    let mut query_values = vec![0.05f32; 32];
    query_values.extend((1..=32).map(|v| v as f32 * 3.0));
    let queries =
        FixedSizeListArray::try_new_from_values(Float32Array::from(query_values.clone()), 32)
            .unwrap();

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, 2).unwrap();
    scan.minimum_nprobes(2).maximum_nprobes(2);
    scan.project(&["i"]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNIvfBatch"),
        "cosine IVF batch KNN should use the shared-scan batch node, got:\n{}",
        plan
    );

    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    assert_batch_matches_single_queries(dataset, &batch, &query_values, 2, true, None, Some(2))
        .await;
}

/// Batch indexed search builds a single shared prefilter for all queries;
/// results must match per-query single search with the same prefilter.
#[tokio::test]
async fn test_batch_knn_indexed_with_prefilter() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();
    let dataset = &test_ds.dataset;
    let (queries, query_values) = batch_knn_two_queries();
    let k = 2;

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    scan.minimum_nprobes(2).maximum_nprobes(2);
    scan.filter("i > 100").unwrap();
    scan.prefilter(true);
    scan.project(&["i"]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNIvfBatch"),
        "prefiltered IVF batch KNN should use the shared-scan batch node, got:\n{}",
        plan
    );

    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    // The shared prefilter must exclude i <= 100 for every query.
    assert!(
        batch["i"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .all(|i| *i > 100),
        "shared prefilter should remove rows with i <= 100"
    );

    let query_indices = batch[QUERY_INDEX_COL].as_primitive::<Int32Type>();
    for query_index in 0..2 {
        let query =
            Float32Array::from(query_values[query_index * 32..(query_index + 1) * 32].to_vec());
        let single = dataset
            .scan()
            .nearest("vec", &query, k)
            .unwrap()
            .minimum_nprobes(2)
            .maximum_nprobes(2)
            .filter("i > 100")
            .unwrap()
            .prefilter(true)
            .project(&["i"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let mask = BooleanArray::from_iter(
            query_indices
                .iter()
                .map(|v| v.map(|v| v == query_index as i32)),
        );
        let slice = arrow::compute::filter_record_batch(&batch, &mask).unwrap();
        assert_eq!(
            slice["i"].as_primitive::<Int32Type>().values(),
            single["i"].as_primitive::<Int32Type>().values(),
            "prefiltered batch query {query_index} should match single-query search"
        );
    }
}

/// Finds the batch vector-search node in a physical plan.
fn find_ann_ivf_batch_exec(plan: &dyn ExecutionPlan) -> Option<&ANNIvfBatchExec> {
    if let Some(batch_exec) = plan.downcast_ref::<ANNIvfBatchExec>() {
        return Some(batch_exec);
    }
    plan.children()
        .into_iter()
        .find_map(|child| find_ann_ivf_batch_exec(child.as_ref()))
}

/// A caller that matches the batch node in a plan reads the search back out
/// of it through the public `io::exec` surface, so the accessors must return
/// what the scanner fed the constructor.
#[rstest]
#[case::no_prefilter(None)]
#[case::prefilter(Some("i > 100"))]
#[tokio::test]
async fn test_batch_knn_indexed_exposes_plan_inputs(#[case] filter: Option<&str>) {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();
    let dataset = &test_ds.dataset;
    let (queries, query_values) = batch_knn_two_queries();

    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, 2).unwrap();
    scan.nprobes(2);
    if let Some(filter) = filter {
        scan.filter(filter).unwrap();
        scan.prefilter(true);
    }
    scan.project(&["i"]).unwrap();

    let plan = scan.create_plan().await.unwrap();
    let batch_exec = find_ann_ivf_batch_exec(plan.as_ref())
        .expect("indexed batch KNN should plan an ANNIvfBatchExec");

    let query = batch_exec.query();
    assert_eq!(query.column, "vec");
    assert_eq!(query.k, 2);
    assert_eq!(query.minimum_nprobes, 2);
    assert_eq!(query.maximum_nprobes, Some(2));
    assert_eq!(query.metric_type, Some(DistanceType::L2));
    assert_eq!(
        query.key.as_primitive::<Float32Type>().values(),
        query_values.as_slice(),
        "query key must hold both query vectors concatenated"
    );

    assert_eq!(batch_exec.query_count(), 2);
    assert_eq!(
        query.key.len() / batch_exec.query_count(),
        32,
        "query count must divide the key into the column's vectors"
    );

    assert_eq!(batch_exec.dataset().uri(), dataset.uri());
    assert_eq!(
        batch_exec.dataset().version().version,
        dataset.version().version
    );

    let expected_indices = dataset.load_indices_by_name("idx").await.unwrap();
    assert!(!expected_indices.is_empty());
    assert_eq!(
        batch_exec
            .indices()
            .iter()
            .map(|index| index.uuid)
            .collect::<Vec<_>>(),
        expected_indices
            .iter()
            .map(|index| index.uuid)
            .collect::<Vec<_>>()
    );

    match (filter, batch_exec.prefilter_source()) {
        (None, PreFilterSource::None) => {}
        (Some(_), PreFilterSource::FilteredRowIds(_)) => {}
        (_, source) => panic!("unexpected prefilter source {source:?} for filter {filter:?}"),
    }

    assert_eq!(batch_exec.schema().field(0).name(), QUERY_INDEX_COL);
}

/// Batch indexed search must merge each query's top-k across multiple delta
/// indices, not just within a single delta.
#[tokio::test]
async fn test_batch_knn_indexed_multiple_deltas() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();
    // Append new data and optimize with `append` to add a second delta
    // index (rather than merging into the existing one).
    test_ds.append_data_with_range(400, 480).await.unwrap();
    test_ds
        .dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let dataset = &test_ds.dataset;
    let segments = dataset.load_indices_by_name("idx").await.unwrap();
    assert!(
        segments.len() >= 2,
        "expected multiple delta index segments to exercise cross-delta merge, got {}",
        segments.len()
    );

    let (queries, query_values) = batch_knn_two_queries();
    let k = 3;
    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, k).unwrap();
    scan.minimum_nprobes(2).maximum_nprobes(2);
    scan.project(&["i"]).unwrap();

    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNIvfBatch"),
        "multi-delta IVF batch KNN should use the shared-scan batch node, got:\n{}",
        plan
    );

    let batch = scan.try_into_batch().await.unwrap();
    assert_query_index_field(&batch);
    assert_batch_matches_single_queries(dataset, &batch, &query_values, k, true, None, Some(2))
        .await;
}

#[rstest]
#[case::single_partition_default(1, false)]
#[case::fixed_full_probe(2, true)]
#[tokio::test]
async fn hamming_range_batch_shares_exhaustive_search_with_flat_tail(
    #[case] partitions: usize,
    #[case] fixed: bool,
) {
    use arrow_array::types::UInt8Type;

    let root = TempStrDir::default();
    let key = |first| std::array::from_fn::<_, 8, _>(|i| if i == 0 { first } else { 0 });
    let rows = |start: i32, keys: &[Option<u8>]| {
        let vectors = FixedSizeListArray::from_iter_primitive::<UInt8Type, _, _>(
            keys.iter()
                .map(|first| first.map(|first| key(first).map(Some))),
            8,
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("vec", vectors.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(
                    start..start + keys.len() as i32,
                )),
                Arc::new(vectors),
            ],
        );
        RecordBatchIterator::new([batch], schema)
    };
    let mut dataset = Dataset::write(
        rows(0, &[Some(0xfe), Some(1), Some(0xf0), None]),
        root.as_ref(),
        None,
    )
    .await
    .unwrap();
    let centroids = FixedSizeListArray::try_new_from_values(
        UInt8Array::from_iter_values((0..partitions as u8).flat_map(key)),
        8,
    )
    .unwrap();
    let ivf = IvfBuildParams::try_with_centroids(partitions, Arc::new(centroids)).unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::with_ivf_flat_params(MetricType::Hamming, ivf),
            true,
        )
        .await
        .unwrap();
    dataset
        .append(rows(4, &[Some(3), None]), None)
        .await
        .unwrap();

    let queries = FixedSizeListArray::try_new_from_values(
        UInt8Array::from_iter_values([0, 0xf0].into_iter().flat_map(key)),
        8,
    )
    .unwrap();
    let mut scan = dataset.scan();
    scan.nearest("vec", &queries, 1)
        .unwrap()
        .prefilter(true)
        .filter("id >= 0")
        .unwrap()
        .project(&["id"])
        .unwrap();
    scan.distance_range(None, Some(8.5));
    if fixed {
        scan.minimum_nprobes(partitions).maximum_nprobes(partitions);
    }
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ANNIvfBatch"), "{plan}");
    assert!(plan.contains("KNNVectorDistance: queries=2"), "{plan}");
    // With two partitions, partition 0 already provides a match within the
    // radius. The closer candidate for the zero key lives in partition 1.
    let result = scan.try_into_batch().await.unwrap();
    let distances = result[DIST_COL].as_primitive::<Float32Type>();
    let queries = result[QUERY_INDEX_COL].as_primitive::<Int32Type>();
    let ids = result["id"].as_primitive::<Int32Type>();
    let mut hits = (0..result.num_rows())
        .map(|row| (queries.value(row), ids.value(row), distances.value(row)))
        .collect::<Vec<_>>();
    hits.sort_by_key(|hit| hit.0);
    assert_eq!(hits, [(0, 1, 1.0), (1, 2, 0.0)]);
}

#[tokio::test]
async fn test_can_project_distance() {
    let test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    let dataset = &test_ds.dataset;

    let mut scan = dataset.scan();
    let key: Float32Array = (32..64).map(|v| v as f32).collect();
    scan.nearest("vec", &key, 5).unwrap();
    scan.refine(5);
    scan.project(&["_distance"]).unwrap();

    let batch = scan.try_into_batch().await.unwrap();

    assert_eq!(batch.num_rows(), 5);
    assert_eq!(batch.num_columns(), 1);
}

#[rstest]
#[tokio::test]
async fn test_knn_residual_partial_scalar_coverage(#[values(false, true)] stable_ids: bool) {
    let mut ds = TestVectorDataset::new(LanceFileVersion::Stable, stable_ids)
        .await
        .unwrap();
    ds.make_rq_vector_index(4).await.unwrap();
    ds.append_new_data().await.unwrap();
    ds.make_scalar_index().await.unwrap();

    // With full scalar coverage, the residual lookup can prune vector reads.
    let mut covered = ds.dataset.scan();
    covered
        .nearest("vec", &Float32Array::from(vec![0.0; 32]), 9)
        .unwrap()
        .nprobes(2)
        .refine(1)
        .filter("i = 402")
        .unwrap()
        .prefilter(true)
        .project(&["i"])
        .unwrap();
    let plan = covered.explain_plan(false).await.unwrap();
    assert!(plan.matches("ScalarIndexQuery").count() >= 2, "{plan}");
    let batch = covered.try_into_batch().await.unwrap();
    assert_eq!(batch["i"].as_primitive::<Int32Type>().values(), &[402]);

    ds.append_data_with_range(420, 430).await.unwrap();
    ds.dataset.delete("i = 403").await.unwrap();

    let mut scan = ds.dataset.scan();
    scan.nearest("vec", &Float32Array::from(vec![0.0; 32]), 10)
        .unwrap()
        .nprobes(2)
        .refine(1)
        .filter("i IN (1, 402, 403, 421, 422) AND s != 's-422'")
        .unwrap()
        .prefilter(true)
        .project(&["i"])
        .unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    // Both the ANN prefilter and the scalar-covered part of the residual
    // evaluate the index. The second appended fragment has no scalar index.
    assert!(plan.matches("ScalarIndexQuery").count() >= 2, "{plan}");
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(
        batch["i"].as_primitive::<Int32Type>().values(),
        &[421, 402, 1]
    );

    // The first residual fragment has two live hits separated by nonmatches and
    // a deletion. Read through the holes while preserving the scalar selection.
    let mut scan = ds.dataset.scan();
    scan.nearest("vec", &Float32Array::from(vec![0.0; 32]), 10)
        .unwrap()
        .nprobes(2)
        .refine(1)
        .filter("i IN (1, 402, 403, 407, 421, 422)")
        .unwrap()
        .prefilter(true)
        .project(&["i"])
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let mut ids = batch["i"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    assert_eq!(ids, [1, 402, 407, 421, 422]);

    // Only the ANN branch evaluates the index for these simple comparisons
    // on a mixed tail. The residual scan applies the predicate and deletions.
    for (predicate, expected) in [
        ("i < 425", vec![400, 401, 402, 404, 420, 421, 422, 423, 424]),
        ("i = 402", vec![402]),
        ("i = 421", vec![421]),
    ] {
        let mut scan = ds.dataset.scan();
        scan.nearest("vec", &Float32Array::from(vec![0.0; 32]), 9)
            .unwrap()
            .nprobes(2)
            .refine(1)
            .filter(predicate)
            .unwrap()
            .prefilter(true)
            .project(&["i"])
            .unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert_eq!(plan.matches("ScalarIndexQuery").count(), 1, "{plan}");
        assert!(plan.contains("LanceScan:"), "{plan}");
        let batch = scan.try_into_batch().await.unwrap();
        let mut ids = batch["i"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, expected);
    }
}

#[rstest]
#[tokio::test]
async fn test_knn_with_new_data(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut test_ds = TestVectorDataset::new(data_storage_version, stable_row_ids)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();
    test_ds.append_new_data().await.unwrap();
    let dataset = &test_ds.dataset;

    // Create a bunch of queries
    let key: Float32Array = [0f32; 32].into_iter().collect();
    // Set as larger than the number of new rows that aren't in the index to
    // force result sets to be combined between index and flat scan.
    let k = 20;

    #[derive(Debug)]
    struct TestCase {
        filter: Option<&'static str>,
        limit: Option<i64>,
        use_index: bool,
    }

    let mut cases = vec![];
    for filter in [Some("i > 100"), None] {
        for limit in [None, Some(10)] {
            for use_index in [true, false] {
                cases.push(TestCase {
                    filter,
                    limit,
                    use_index,
                });
            }
        }
    }

    // Validate them all.
    for case in cases {
        let mut scanner = dataset.scan();
        scanner
            .nearest("vec", &key, k)
            .unwrap()
            .limit(case.limit, None)
            .unwrap()
            .refine(3)
            .use_index(case.use_index);
        if let Some(filter) = case.filter {
            scanner.filter(filter).unwrap();
        }

        let result = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert!(!result.is_empty());
        let result = concat_batches(&result[0].schema(), result.iter()).unwrap();

        if case.filter.is_some() {
            let result_rows = result.num_rows();
            let expected_rows = case.limit.unwrap_or(k as i64) as usize;
            assert!(
                result_rows <= expected_rows,
                "Expected less than {} rows, got {}",
                expected_rows,
                result_rows
            );
        } else {
            // Exactly equal count
            assert_eq!(result.num_rows(), case.limit.unwrap_or(k as i64) as usize);
        }

        // Top one should be the first value of new data
        assert_eq!(
            as_primitive_array::<Int32Type>(result.column(0).as_ref()).value(0),
            400
        );
    }
}

#[rstest]
#[tokio::test]
async fn test_knn_with_prefilter(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut test_ds = TestVectorDataset::new(data_storage_version, stable_row_ids)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();
    let dataset = &test_ds.dataset;

    let mut scan = dataset.scan();
    let key: Float32Array = (32..64).map(|v| v as f32).collect();
    scan.filter("i > 100").unwrap();
    scan.prefilter(true);
    scan.project(&["i", "vec"]).unwrap();
    scan.nearest("vec", &key, 5).unwrap();
    scan.use_index(false);

    let results = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    assert_eq!(results.len(), 1);
    let batch = &results[0];

    assert_eq!(batch.num_rows(), 5);
    assert_eq!(
        batch.schema().as_ref(),
        &ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, true),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    32,
                ),
                true,
            ),
            ArrowField::new(DIST_COL, DataType::Float32, true),
        ])
        .with_metadata(HashMap::from([(
            "dataset".to_string(),
            "vector".to_string()
        )]))
    );

    // These match the query exactly.  The 5 results must include these 3.
    let exact_i = BTreeSet::from_iter(vec![161, 241, 321]);
    // These also include those 1 off from the query.  The remaining 2 results must be in this set.
    let close_i = BTreeSet::from_iter(vec![161, 241, 321, 160, 162, 240, 242, 320, 322]);
    let column_i = batch.column_by_name("i").unwrap();
    let actual_i: BTreeSet<i32> = as_primitive_array::<Int32Type>(column_i.as_ref())
        .values()
        .iter()
        .copied()
        .collect();
    assert!(exact_i.is_subset(&actual_i));
    assert!(actual_i.is_subset(&close_i));
}

#[rstest]
#[tokio::test]
async fn test_knn_filter_new_data(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] stable_row_ids: bool,
) {
    // This test verifies that a filter (prefilter or postfilter) gets applied to the flat KNN results
    // in a combined KNN scan (a scan that combines results from an indexed ANN with an unindexed flat
    // search of new data)
    let mut test_ds = TestVectorDataset::new(data_storage_version, stable_row_ids)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();
    test_ds.append_new_data().await.unwrap();
    let dataset = &test_ds.dataset;

    // This query will match exactly the new row with i = 400 which should be excluded by the prefilter
    let key: Float32Array = [0f32; 32].into_iter().collect();

    let mut query = dataset.scan();
    query.nearest("vec", &key, 20).unwrap();

    // Sanity check that 400 is in our results
    let results = query
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let results_i = results[0]["i"]
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();

    assert!(results_i.contains(&400));

    // Both prefilter and postfilter should remove 400 from our results
    for prefilter in [false, true] {
        let mut query = dataset.scan();
        query
            .filter("i != 400")
            .unwrap()
            .prefilter(prefilter)
            .nearest("vec", &key, 20)
            .unwrap();

        let results = query
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let results_i = results[0]["i"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();

        assert!(!results_i.contains(&400));
    }
}

#[rstest]
#[tokio::test]
async fn test_knn_with_filter(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] stable_row_ids: bool,
) {
    let test_ds = TestVectorDataset::new(data_storage_version, stable_row_ids)
        .await
        .unwrap();
    let dataset = &test_ds.dataset;

    let mut scan = dataset.scan();
    let key: Float32Array = (32..64).map(|v| v as f32).collect();
    scan.nearest("vec", &key, 5).unwrap();
    scan.filter("i > 100").unwrap();
    scan.project(&["i", "vec"]).unwrap();
    scan.refine(5);

    let results = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    assert_eq!(results.len(), 1);
    let batch = &results[0];

    assert_eq!(batch.num_rows(), 3);
    assert_eq!(
        batch.schema().as_ref(),
        &ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, true),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    32,
                ),
                true,
            ),
            ArrowField::new(DIST_COL, DataType::Float32, true),
        ])
        .with_metadata(HashMap::from([(
            "dataset".to_string(),
            "vector".to_string()
        )]))
    );

    let expected_i = BTreeSet::from_iter(vec![161, 241, 321]);
    let column_i = batch.column_by_name("i").unwrap();
    let actual_i: BTreeSet<i32> = as_primitive_array::<Int32Type>(column_i.as_ref())
        .values()
        .iter()
        .copied()
        .collect();
    assert_eq!(expected_i, actual_i);
}

#[rstest]
#[case::nearest_only(false, None, false)]
#[case::late_materialization(true, None, false)]
#[case::late_materialization_limit(true, Some(0), false)]
#[case::late_materialization_offset(true, Some(37), false)]
#[case::nulls_and_ties(true, Some(37), true)]
#[tokio::test(flavor = "multi_thread")]
async fn test_flat_knn_large_limit_preserves_global_order(
    #[case] materialize_id: bool,
    #[case] offset: Option<usize>,
    #[case] nulls_and_ties: bool,
) {
    // Cover both the root merge (#7865) and a merge below GlobalLimitExec
    // followed by late materialization (lancedb/lancedb#4214).
    let rows = 12_288usize;
    let k = 9_000usize; // Span multiple default-sized output batches.
    let vector_value = |id: usize| {
        if nulls_and_ties {
            (rows - id).div_ceil(2)
        } else {
            rows - id
        }
    };
    let mut vectors = array::cycle_vec(
        array::cycle::<Float32Type>((0..rows).map(|id| vector_value(id) as f32).collect()),
        Dimension::from(1),
    );
    if nulls_and_ties {
        vectors = vectors.with_nulls(&[false, false, false, true]);
    }
    let dataset = gen_batch()
        .col("id", array::step::<UInt32Type>())
        .col("vec", vectors)
        .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(4_096))
        .await
        .unwrap();

    let query = Float32Array::from(vec![0.0]);
    let mut scan = dataset.scan();
    scan.nearest("vec", &query, k + offset.unwrap_or(0))
        .unwrap();
    scan.target_parallelism(8);
    if materialize_id {
        scan.project(&["id"]).unwrap();
    } else {
        scan.project(&["vec"]).unwrap();
    }
    if let Some(offset) = offset {
        scan.limit(Some(k as i64), Some(offset as i64)).unwrap();
    }

    let plan = scan.create_plan().await.unwrap();
    let displayed = DisplayableExecutionPlan::new(plan.as_ref())
        .indent(true)
        .to_string();
    assert_eq!(displayed.matches("SortExec:").count(), 1, "{displayed}");
    assert_eq!(
        displayed.contains("source=stream(_rowid)"),
        materialize_id,
        "{displayed}"
    );
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), k);
    let distances = batch[DIST_COL].as_primitive::<Float32Type>();
    assert_eq!(distances.null_count(), 0);
    let mut expected_ids = (0..rows)
        .filter(|id| !nulls_and_ties || id % 4 != 3)
        .collect::<Vec<_>>();
    expected_ids.sort_by_key(|id| (vector_value(*id), *id));
    for (rank, id) in expected_ids
        .into_iter()
        .skip(offset.unwrap_or(0))
        .take(k)
        .enumerate()
    {
        let value = vector_value(id) as f32;
        assert_eq!(distances.value(rank), value * value);
        if materialize_id {
            // Distances decrease with row id; ties use ascending row id.
            assert_eq!(
                batch["id"].as_primitive::<UInt32Type>().value(rank),
                id as u32
            );
        }
    }
    // Catch the ordering contract deterministically even if this execution
    // happened to receive the parallel batches in distance order.
    assert!(
        plan.output_ordering().is_some(),
        "flat KNN must retain its output ordering:\n{displayed}"
    );
}

#[rstest]
#[case::flat(false, None, None)]
#[case::indexed(true, None, None)]
#[case::indexed_filter(true, Some("id >= 3"), None)]
#[case::indexed_refine(true, None, Some(2))]
#[tokio::test]
async fn test_knn_large_k_with_few_rows(
    #[case] build_index: bool,
    #[case] filter: Option<&str>,
    #[case] refine_factor: Option<u32>,
    #[values(2, (isize::MAX as usize / std::mem::size_of::<u64>()) + 1)] k: usize,
    #[values(false, true)] null_vectors: bool,
) {
    let mut vectors = array::cycle_vec(array::step::<Float32Type>(), Dimension::from(2));
    if null_vectors {
        vectors = vectors.with_nulls(&[false, false, false, true]);
    }
    let mut dataset = gen_batch()
        .col("id", array::step::<UInt32Type>())
        .col("vec", vectors)
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    if build_index {
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("vec_idx".to_owned()),
                &VectorIndexParams::ivf_flat(1, MetricType::L2),
                false,
            )
            .await
            .unwrap();
    }
    let mut scan = dataset.scan();
    scan.nearest("vec", &Float32Array::from(vec![0.0, 0.0]), k)
        .unwrap();
    scan.use_index(build_index).project(&["id"]).unwrap();
    if let Some(filter) = filter {
        scan.filter(filter).unwrap().prefilter(true);
    }
    if let Some(factor) = refine_factor {
        scan.refine(factor);
    }
    let batch = scan.try_into_batch().await.unwrap();
    let expected = (0_u32..8)
        .filter(|id| !null_vectors || id % 4 != 3)
        .filter(|id| filter.is_none() || *id >= 3)
        .take(k)
        .collect::<Vec<_>>();
    let actual = batch["id"].as_primitive::<UInt32Type>();
    assert_eq!(actual.values().as_ref(), expected);
    let matches = actual
        .values()
        .iter()
        .filter(|id| expected.contains(id))
        .count();
    let recall = matches as f32 / expected.len() as f32;
    assert!(
        recall >= 0.5,
        "recall={recall}, k={k}, indexed={build_index}"
    );
    let distances = batch[DIST_COL].as_primitive::<Float32Type>();
    for (id, distance) in actual.values().iter().zip(distances.values()) {
        let x = (id * 2) as f32;
        let y = x + 1.0;
        assert_eq!(*distance, x * x + y * y);
    }
}

#[rstest]
#[tokio::test]
async fn test_refine_factor(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] stable_row_ids: bool,
) {
    let test_ds = TestVectorDataset::new(data_storage_version, stable_row_ids)
        .await
        .unwrap();
    let dataset = &test_ds.dataset;

    let mut scan = dataset.scan();
    let key: Float32Array = (32..64).map(|v| v as f32).collect();
    scan.nearest("vec", &key, 5).unwrap();
    scan.refine(5);

    let results = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    assert_eq!(results.len(), 1);
    let batch = &results[0];

    assert_eq!(batch.num_rows(), 5);
    assert_eq!(
        batch.schema().as_ref(),
        &ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, true),
            ArrowField::new("s", DataType::Utf8, true),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    32,
                ),
                true,
            ),
            ArrowField::new(DIST_COL, DataType::Float32, true),
        ])
        .with_metadata(HashMap::from([(
            "dataset".to_string(),
            "vector".to_string()
        )]))
    );

    let expected_i = BTreeSet::from_iter(vec![1, 81, 161, 241, 321]);
    let column_i = batch.column_by_name("i").unwrap();
    let actual_i: BTreeSet<i32> = as_primitive_array::<Int32Type>(column_i.as_ref())
        .values()
        .iter()
        .copied()
        .collect();
    assert_eq!(expected_i, actual_i);
}

#[tokio::test]
async fn test_binary_vectors_invalid_distance_error() {
    let (_tmp_dir, dataset) = make_binary_vector_dataset().await.unwrap();
    let query = UInt8Array::from(vec![0b0000_1111u8, 0, 0, 0]);

    let mut scan = dataset.scan();
    scan.nearest("bin", &query, 1).unwrap();
    scan.distance_metric(DistanceType::L2);

    let err = scan.try_into_batch().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }));
    let message = err.to_string();
    assert!(
        message.contains("l2") && message.contains("UInt8"),
        "unexpected message: {message}"
    );
}

/// Test that when query specifies a metric different from the index,
/// we fall back to flat search and return correct distances.
/// Regression test for https://github.com/lance-format/lance/issues/5608
#[tokio::test]
async fn test_knn_metric_mismatch_falls_back_to_flat_search() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    // Create IVF_PQ index with L2 metric
    test_ds.make_vector_index().await.unwrap();

    let dataset = &test_ds.dataset;
    let key: Float32Array = (32..64).map(|v| v as f32).collect();

    // Query with Dot metric (different from the L2 index)
    let mut scan = dataset.scan();
    scan.nearest("vec", &key, 5).unwrap();
    scan.distance_metric(DistanceType::Dot);

    // Verify the explain plan does NOT show ANNSubIndex (should use flat search)
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        !plan.contains("ANNSubIndex"),
        "Expected flat search, but got ANN index in plan:\n{}",
        plan
    );
    // Should show flat KNN with Dot metric (metric is displayed lowercase)
    assert!(
        plan.contains("KNNVectorDistance") && plan.to_lowercase().contains("dot"),
        "Expected flat KNN with Dot metric in plan:\n{}",
        plan
    );

    // Also verify the distances are different from L2 results
    let dot_batch = dataset
        .scan()
        .nearest("vec", &key, 5)
        .unwrap()
        .distance_metric(DistanceType::Dot)
        .try_into_batch()
        .await
        .unwrap();

    let l2_batch = dataset
        .scan()
        .nearest("vec", &key, 5)
        .unwrap()
        .distance_metric(DistanceType::L2)
        .try_into_batch()
        .await
        .unwrap();

    let dot_distances: Vec<f32> = dot_batch
        .column_by_name(DIST_COL)
        .unwrap()
        .as_primitive::<Float32Type>()
        .values()
        .to_vec();
    let l2_distances: Vec<f32> = l2_batch
        .column_by_name(DIST_COL)
        .unwrap()
        .as_primitive::<Float32Type>()
        .values()
        .to_vec();

    // Dot and L2 distances should be different (this verifies we're using the correct metric)
    assert_ne!(dot_distances, l2_distances);
}

/// Test that when query does not specify a metric, we use the index's metric.
/// Regression test for https://github.com/lance-format/lance/issues/5608
#[tokio::test]
async fn test_knn_no_metric_uses_index_metric() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    // Create IVF_PQ index with L2 metric
    test_ds.make_vector_index().await.unwrap();

    let dataset = &test_ds.dataset;
    let key: Float32Array = (32..64).map(|v| v as f32).collect();

    // Query without specifying metric
    let mut scan = dataset.scan();
    scan.nearest("vec", &key, 5).unwrap();
    // Don't call distance_metric() - should use index's L2

    // Verify the explain plan shows ANNSubIndex with L2 metric
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNSubIndex") && plan.to_lowercase().contains("l2"),
        "Expected ANN index with L2 metric in plan:\n{}",
        plan
    );
}

#[tokio::test]
async fn test_refined_knn_merges_tied_indexed_and_appended_rows() {
    let fixture = FragmentVectorFixture::new(true, true).await;
    let query = Float32Array::from(vec![101.0, 0.0, 0.0, 0.0]);
    // The indexed row at x=100 and the appended row at x=102 tie on the
    // inclusive lower bound. The indexed x=101 and x=103 are outside [1, 4).
    let expected_ids = [16, 48];
    let expected_x = [100.0, 102.0];
    for k in [1, 2, 3] {
        let mut scan = fixture.dataset.scan();
        scan.nearest("vec", &query, k)
            .unwrap()
            .nprobes(1)
            .refine(2)
            .distance_range(Some(1.0), Some(4.0))
            .project(&["id", "vec", DIST_COL])
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>().values();
        assert_eq!(ids.as_ref(), &expected_ids[..k.min(2)]);
        for (row, x) in expected_x.iter().take(batch.num_rows()).enumerate() {
            assert_eq!(
                batch[DIST_COL].as_primitive::<Float32Type>().value(row),
                1.0
            );
            let vector = batch["vec"].as_fixed_size_list().value(row);
            assert_eq!(
                vector.as_primitive::<Float32Type>().values().as_ref(),
                &[*x, 0.0, 0.0, 0.0]
            );
        }
    }
}

/// A cosine SQ index ranks as twice `1 - cos`, so a refined search that also
/// applied the range inside the index would drop rows whose exact distance
/// is in range.
#[tokio::test]
async fn test_refined_knn_applies_distance_range_to_exact_distances() {
    use lance_linalg::distance::cosine_distance;

    const DIM: usize = 16;
    const ROWS: usize = 2000;
    let mut seed: u64 = 42;
    let values: Vec<f32> = (0..ROWS * DIM)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        })
        .collect();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "vec",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        true,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(
            FixedSizeListArray::try_new_from_values(Float32Array::from(values.clone()), DIM as i32)
                .unwrap(),
        )],
    )
    .unwrap();
    let tmp = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &tmp,
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::with_ivf_hnsw_sq_params(
                DistanceType::Cosine,
                IvfBuildParams::new(1),
                HnswBuildParams::default(),
                SQBuildParams::default(),
            ),
            true,
        )
        .await
        .unwrap();

    let query = values[..DIM].to_vec();
    let mut exact: Vec<f32> = values
        .as_chunks::<DIM>()
        .0
        .iter()
        .map(|row| cosine_distance(&query, row))
        .collect();
    exact.sort_by(f32::total_cmp);
    // Rows from the 20th nearest out, capped so that `upper <= 2 * lower`:
    // no row is in range on both the exact and the doubled scale.
    let lower = exact[20];
    let upper = exact[60].min(2.0 * lower);
    assert!(upper > lower);

    let batch = dataset
        .scan()
        .nearest("vec", &Float32Array::from(query), 5)
        .unwrap()
        .distance_metric(DistanceType::Cosine)
        .refine(1)
        .distance_range(Some(lower), Some(upper))
        .try_into_batch()
        .await
        .unwrap();
    let distances = batch[DIST_COL].as_primitive::<Float32Type>().values();
    assert!(!distances.is_empty(), "no rows within the exact range");
    for distance in distances {
        assert!(
            (lower..upper).contains(distance),
            "{distance} is outside [{lower}, {upper})"
        );
    }
}

/// PQ distances are approximate, so a row in range by its exact distance can be
/// past the upper bound by its PQ distance, even an exact copy of the query.
/// Refinement has to see those rows to apply the range to exact distances.
#[rstest]
#[case::single(false, true, 0, 3)]
#[case::single_parallel(false, true, 2, 3)]
#[case::single_adaptive(false, false, 0, 3)]
#[case::single_adaptive_parallel(false, false, 2, 3)]
#[case::batch(true, true, 0, 3)]
#[case::batch_adaptive(true, false, 0, 3)]
#[case::batch_adaptive_factor_one(true, false, 0, 1)]
#[tokio::test]
async fn test_refined_knn_keeps_in_range_rows_past_the_approximate_upper_bound(
    #[case] is_batch: bool,
    #[case] fixed_probes: bool,
    #[case] query_parallelism: i32,
    #[case] refine_factor: u32,
) {
    const DIM: usize = 8;
    const ROWS: usize = 64;
    let fsl = |values: Vec<f32>| {
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32).unwrap()
    };

    // Row `i` holds `[i; 8]`. The codebook rounds every value to a multiple of
    // 16, so the PQ distances of one group of rows are equal.
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "vec",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        true,
    )]));
    let rows = (0..ROWS).flat_map(|row| [row as f32; DIM]).collect();
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl(rows))]).unwrap();
    let tmp = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &tmp,
        None,
    )
    .await
    .unwrap();
    let centroids = fsl([16.0; DIM].into_iter().chain([48.0; DIM]).collect());
    let codebook = (0..4)
        .flat_map(|_| (-128..128).flat_map(|code| [code as f32 * 16.0; DIM / 4]))
        .collect::<Vec<_>>();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::with_ivf_pq_params(
                DistanceType::L2,
                IvfBuildParams::try_with_centroids(2, Arc::new(centroids)).unwrap(),
                PQBuildParams::with_codebook(4, 8, Arc::new(Float32Array::from(codebook))),
            ),
            true,
        )
        .await
        .unwrap();

    // The last range spans both partitions and holds fewer rows than `k`, so
    // an adaptive search has to go on past the nearest partition.
    for (query, k, lower, upper) in [
        (5.0_f32, 10, None, 100.0),
        (5.0, 10, Some(8.0), 100.0),
        (30.0, 20, None, 648.1),
    ] {
        // One candidate per result is enough only when `k` covers the table.
        let k = if refine_factor == 1 { ROWS } else { k };
        let search = |use_index: bool| {
            let mut scan = dataset.scan();
            if is_batch {
                let queries = fsl([query; DIM].into_iter().chain([query + 1.0; DIM]).collect());
                scan.nearest("vec", &queries, k).unwrap();
            } else {
                scan.nearest("vec", &Float32Array::from(vec![query; DIM]), k)
                    .unwrap();
            }
            scan.use_index(use_index)
                .distance_range(lower, Some(upper))
                .with_row_id();
            if use_index {
                scan.minimum_nprobes(if fixed_probes { 2 } else { 1 })
                    .query_parallelism(query_parallelism)
                    .refine(refine_factor);
                if fixed_probes {
                    scan.maximum_nprobes(2);
                }
            }
            async move {
                let batch = scan.try_into_batch().await.unwrap();
                let query_indices = if is_batch {
                    batch[QUERY_INDEX_COL]
                        .as_primitive::<Int32Type>()
                        .values()
                        .to_vec()
                } else {
                    vec![0; batch.num_rows()]
                };
                // Distances are whole numbers, so comparing them as integers is exact.
                query_indices
                    .into_iter()
                    .zip(batch_row_ids(&batch))
                    .zip(batch[DIST_COL].as_primitive::<Float32Type>().values())
                    .map(|((query_index, row_id), distance)| {
                        (query_index, row_id, *distance as u32)
                    })
                    .collect::<BTreeSet<_>>()
            }
        };
        let expected = search(false).await;
        assert!(!expected.is_empty());
        assert_eq!(
            search(true).await,
            expected,
            "query={query}, k={k}, range=({lower:?}, {upper})"
        );
    }
}

/// Multivector document scores are approximate as well, so refinement also has
/// to see documents past the upper bound by their WARP or XTR score.
#[rstest]
#[case::warp(false)]
#[case::xtr(true)]
#[tokio::test]
async fn test_refined_multivector_knn_keeps_in_range_rows_past_the_approximate_upper_bound(
    #[case] has_graph: bool,
) {
    const DIM: usize = 8;
    const ROWS: i32 = 64;
    let unit = |degrees: f32| {
        let mut vector = [0.0; DIM];
        (vector[1], vector[0]) = degrees.to_radians().sin_cos();
        vector
    };
    let fsl = |values: Vec<f32>| {
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32).unwrap()
    };

    // Document `i` holds one vector at `2 * i` degrees. The codebook rounds
    // directions to multiples of 45 degrees, relative to a centroid at zero.
    let vectors = fsl((0..ROWS).flat_map(|row| unit(2.0 * row as f32)).collect());
    let documents = ListArray::new(
        Arc::new(ArrowField::new("item", vectors.data_type().clone(), true)),
        OffsetBuffer::from_lengths(vec![1; ROWS as usize]),
        Arc::new(vectors),
        None,
    );
    let batch = RecordBatch::try_from_iter([("vec", Arc::new(documents) as ArrayRef)]).unwrap();
    let schema = batch.schema();
    let tmp = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &tmp,
        None,
    )
    .await
    .unwrap();
    let mut codebook = vec![0.0; 4 * 256 * (DIM / 4)];
    for code in 0..256 {
        let direction = unit(45.0 * (code % 8) as f32);
        codebook[2 * code] = direction[0] - 1.0;
        codebook[2 * code + 1] = direction[1];
    }
    let centroid = fsl(unit(0.0).to_vec());
    let ivf = IvfBuildParams::try_with_centroids(1, Arc::new(centroid)).unwrap();
    let pq = PQBuildParams::with_codebook(4, 8, Arc::new(Float32Array::from(codebook)));
    let params = if has_graph {
        VectorIndexParams::with_ivf_hnsw_pq_params(
            DistanceType::Cosine,
            ivf,
            HnswBuildParams::default(),
            pq,
        )
    } else {
        VectorIndexParams::with_ivf_pq_params(DistanceType::Cosine, ivf, pq)
    };
    dataset
        .create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();

    // Document 10 is a copy of the query, at a PQ distance of about 0.06.
    let query = Float32Array::from(unit(20.0).to_vec());
    let search = |use_index: bool| {
        let mut scan = dataset.scan();
        scan.nearest("vec", &query, 10)
            .unwrap()
            .distance_metric(DistanceType::Cosine)
            .use_index(use_index)
            .distance_range(None, Some(0.01))
            .with_row_id();
        if use_index {
            scan.nprobes(1).ef(2000).refine(6);
        }
        async move {
            let batch = scan.try_into_batch().await.unwrap();
            batch_row_ids(&batch).into_iter().collect::<BTreeSet<_>>()
        }
    };
    let expected = search(false).await;
    assert_eq!(expected, (6..=14).collect());
    assert_eq!(search(true).await, expected);
}

const NEAR_DIM: usize = 64;
const NEAR_QUERIES: usize = 16;

/// 256 random rows under a 2-bit RQ index, and queries that are the first rows
/// plus 2% noise.
///
/// The noise moves the exact distance of a query to its source row by its
/// square, but the RQ estimate in proportion. The estimate is then as likely
/// below zero as above, by far more than rounding. All other rows are far away:
/// over 20 for L2 and 0.25 for cosine.
///
/// Row `i` is moved by `spread` along axis `i % num_partitions`, and the
/// centroids lie there too. The rotation is fixed so the estimates repeat.
async fn near_duplicate_rq_dataset(
    index: IndexType,
    metric: DistanceType,
    is_multivector: bool,
    num_partitions: usize,
    spread: f32,
) -> (Dataset, FixedSizeListArray) {
    const ROWS: usize = 256;
    let fsl = |values: Vec<f32>| {
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), NEAR_DIM as i32)
            .unwrap()
    };
    let mut rng = StdRng::seed_from_u64(42);
    let mut values = (0..ROWS * NEAR_DIM)
        .map(|_| rng.random_range(-1.75_f32..1.75))
        .collect::<Vec<_>>();
    for row in 0..ROWS {
        values[row * NEAR_DIM + row % num_partitions] += spread;
    }
    let queries = fsl(values[..NEAR_QUERIES * NEAR_DIM]
        .iter()
        .map(|value| value + 0.02 * rng.random_range(-1.75_f32..1.75))
        .collect());
    let mut centroids = vec![0.0; num_partitions * NEAR_DIM];
    for partition in 0..num_partitions {
        centroids[partition * NEAR_DIM + partition] = spread;
    }

    let vectors = fsl(values);
    let column: ArrayRef = if is_multivector {
        Arc::new(ListArray::new(
            Arc::new(ArrowField::new("item", vectors.data_type().clone(), true)),
            OffsetBuffer::from_lengths(vec![1; ROWS]),
            Arc::new(vectors),
            None,
        ))
    } else {
        Arc::new(vectors)
    };
    let ids = Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef;
    let batch = RecordBatch::try_from_iter([("id", ids), ("vec", column)]).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let ivf = IvfBuildParams::try_with_centroids(num_partitions, Arc::new(fsl(centroids))).unwrap();
    let mut rq = RQBuildParams::with_rotation_type(2, RQRotationType::Fast);
    let mut rotation = RabitQuantizer::new::<Float32Type>(2, NEAR_DIM as i32)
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
    let params = match index {
        IndexType::IvfRq => VectorIndexParams::with_ivf_rq_params(metric, ivf, rq),
        IndexType::IvfHnswRq => {
            let hnsw = HnswBuildParams::default().num_edges(8).ef_construction(32);
            VectorIndexParams::with_ivf_hnsw_rq_params(metric, ivf, hnsw, rq)
        }
        _ => unreachable!(),
    };
    dataset
        .create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    (dataset, queries)
}

/// The query of the first ANN node that searches partitions.
fn find_ann_query(plan: &dyn ExecutionPlan) -> Option<&Query> {
    if let Some(ann) = plan.downcast_ref::<ANNIvfBatchExec>() {
        return Some(ann.query());
    }
    if let Some(ann) = plan.downcast_ref::<ANNIvfSubIndexExec>() {
        return Some(ann.query());
    }
    plan.children()
        .into_iter()
        .find_map(|child| find_ann_query(child.as_ref()))
}

/// An RQ estimate can be negative, which no exact L2 or cosine distance is. A
/// lower bound of zero must not drop those rows, whichever way the index is
/// searched.
#[rstest]
#[tokio::test]
async fn test_rq_zero_lower_bound_keeps_near_matches(
    #[values(IndexType::IvfRq, IndexType::IvfHnswRq)] index: IndexType,
    #[values(DistanceType::L2, DistanceType::Cosine)] metric: DistanceType,
    #[values(None, Some(4))] refine: Option<u32>,
) {
    let (mut dataset, queries) = near_duplicate_rq_dataset(index, metric, false, 2, 0.25).await;
    let upper = if metric == DistanceType::L2 {
        20.0
    } else {
        0.25
    };
    let in_range = (Some(0.0), Some(upper));

    let scan = |dataset: &Dataset, query: &dyn Array, range: (Option<f32>, Option<f32>)| {
        let mut scan = dataset.scan();
        scan.nearest("vec", query, 10)
            .unwrap()
            .distance_metric(metric)
            .nprobes(2)
            .ef(256)
            .distance_range(range.0, range.1)
            .project(&["id"])
            .unwrap();
        if let Some(factor) = refine {
            scan.refine(factor);
        }
        scan
    };
    let distances = |batch: &RecordBatch| {
        batch[DIST_COL]
            .as_primitive::<Float32Type>()
            .values()
            .to_vec()
    };
    // `(query index, id)` of every row.
    let matches = |batch: &RecordBatch| {
        batch[QUERY_INDEX_COL]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .zip(batch["id"].as_primitive::<Int32Type>().values().to_vec())
            .collect::<BTreeSet<_>>()
    };
    let sources = (0..NEAR_QUERIES as i32)
        .map(|query| (query, query))
        .collect::<BTreeSet<_>>();

    let mut exact = scan(&dataset, &queries, in_range);
    let exact = exact.use_index(false).try_into_batch().await.unwrap();
    assert_eq!(matches(&exact), sources);

    // Without a lower bound the index finds every row, some at a negative
    // distance. A lower bound of zero changes neither.
    let unbounded = scan(&dataset, &queries, (None, Some(upper)))
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(matches(&unbounded), sources);
    assert_eq!(
        distances(&unbounded).iter().any(|distance| *distance < 0.0),
        refine.is_none()
    );
    let bounded_scan = scan(&dataset, &queries, in_range);
    let batch = bounded_scan.try_into_batch().await.unwrap();
    assert_eq!(matches(&batch), sources, "batch");
    assert_eq!(distances(&batch), distances(&unbounded));

    // The bound is part of the serialized plan, so it has to be finite.
    let plan = bounded_scan.create_plan().await.unwrap();
    let ann_query = find_ann_query(plan.as_ref()).unwrap();
    assert!(ann_query.lower_bound.unwrap().is_finite());

    let batch = scan(&dataset, &queries, (Some(0.0), None))
        .try_into_batch()
        .await
        .unwrap();
    assert!(matches(&batch).is_superset(&sources), "no upper bound");

    for query in 0..NEAR_QUERIES {
        let batch = scan(&dataset, &queries.value(query), in_range)
            .try_into_batch()
            .await
            .unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>().values();
        assert_eq!(ids, &[query as i32], "single");
    }

    let mut filtered = scan(&dataset, &queries, in_range);
    filtered.filter("id % 2 = 0").unwrap().prefilter(true);
    let batch = filtered.try_into_batch().await.unwrap();
    let mut even = sources.clone();
    even.retain(|(_, id)| id % 2 == 0);
    assert_eq!(matches(&batch), even, "prefilter");

    if index == IndexType::IvfRq {
        let mut quantized = scan(&dataset, &queries, in_range);
        quantized.quantized_refine(4);
        let batch = quantized.try_into_batch().await.unwrap();
        assert_eq!(matches(&batch), sources, "quantized refine");
    }

    // The index's candidates are merged with rows outside the index.
    let first_unindexed = 1000;
    let unindexed = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![first_unindexed])) as ArrayRef,
        ),
        ("vec", Arc::new(queries.slice(1, 1)) as ArrayRef),
    ])
    .unwrap();
    let schema = unindexed.schema();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(unindexed)], schema), None)
        .await
        .unwrap();
    let batch = scan(&dataset, &queries, in_range)
        .try_into_batch()
        .await
        .unwrap();
    let mut indexed = matches(&batch);
    indexed.retain(|(_, id)| *id < first_unindexed);
    assert_eq!(indexed, sources, "unindexed rows");
}

/// WARP (IVF_RQ) and XTR (IVF_HNSW_RQ) bound a document by its approximate
/// distance as well.
#[rstest]
#[tokio::test]
async fn test_rq_zero_lower_bound_keeps_near_multivector_matches(
    #[values(IndexType::IvfRq, IndexType::IvfHnswRq)] index: IndexType,
    #[values(None, Some(4))] refine: Option<u32>,
) {
    let (dataset, queries) =
        near_duplicate_rq_dataset(index, DistanceType::Cosine, true, 2, 0.25).await;
    for query in 0..NEAR_QUERIES {
        for use_index in [false, true] {
            let mut scan = dataset.scan();
            scan.nearest("vec", &queries.value(query), 10)
                .unwrap()
                .distance_metric(DistanceType::Cosine)
                .use_index(use_index)
                .nprobes(2)
                .ef(256)
                .distance_range(Some(0.0), Some(0.25))
                .project(&["id"])
                .unwrap();
            if use_index && let Some(factor) = refine {
                scan.refine(factor);
            }
            let batch = scan.try_into_batch().await.unwrap();
            let ids = batch["id"].as_primitive::<Int32Type>().values();
            assert_eq!(ids, &[query as i32], "use_index={use_index}");
        }
    }
}

/// Late search can return the rows of a selective prefilter without scoring
/// them, at an infinite distance. A search with a lower bound of zero has a
/// range, so it must score them.
#[rstest]
#[tokio::test]
async fn test_rq_zero_lower_bound_scores_every_row(
    #[values(IndexType::IvfRq, IndexType::IvfHnswRq)] index: IndexType,
) {
    // The allowed rows lie in 16 of the 32 partitions.
    let (dataset, queries) =
        near_duplicate_rq_dataset(index, DistanceType::L2, false, 32, 40.0).await;
    let allowed = 0..NEAR_QUERIES as i32;
    for query in 0..NEAR_QUERIES {
        let mut scan = dataset.scan();
        scan.nearest("vec", &queries.value(query), allowed.len())
            .unwrap()
            .minimum_nprobes(2)
            .distance_range(Some(0.0), None)
            .filter(&format!("id < {}", allowed.end))
            .unwrap()
            .prefilter(true)
            .project(&["id"])
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, allowed.clone().collect::<Vec<_>>(), "query={query}");
        let distances = batch[DIST_COL].as_primitive::<Float32Type>().values();
        assert!(distances.iter().all(|distance| distance.is_finite()));
    }
}

/// The manifest can declare another type for an RQ index. The files decide.
#[tokio::test]
async fn test_rq_zero_lower_bound_uses_the_physical_index_type() {
    let metric = DistanceType::L2;
    let (mut dataset, queries) =
        near_duplicate_rq_dataset(IndexType::IvfRq, metric, false, 2, 0.25).await;
    let original = dataset.load_indices().await.unwrap()[0].clone();
    let modified = lance_table::format::IndexMetadata {
        index_details: Some(Arc::new(
            crate::index::vector::details::vector_index_details(
                &VectorIndexParams::ivf_flat(2, metric),
                None,
            ),
        )),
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

    for query in 0..NEAR_QUERIES {
        let mut scan = dataset.scan();
        scan.nearest("vec", &queries.value(query), 10)
            .unwrap()
            .distance_metric(metric)
            .nprobes(2)
            .distance_range(Some(0.0), Some(20.0))
            .project(&["id"])
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>().values();
        assert_eq!(ids, &[query as i32]);
    }
}

/// Cursor pagination returns RQ estimates as they are, and bounds them itself.
/// With one row per page, the second page resumes after a negative distance.
#[rstest]
#[tokio::test]
async fn test_rq_zero_lower_bound_keeps_near_paginated_matches(
    #[values(DistanceType::L2, DistanceType::Cosine)] metric: DistanceType,
) {
    MockClock::set_system_time(Duration::from_secs(1_700_000_000));
    let (dataset, queries) =
        near_duplicate_rq_dataset(IndexType::IvfRq, metric, false, 2, 0.25).await;
    let mut has_negative_distance = false;
    for query in 0..NEAR_QUERIES {
        let mut pages = Vec::new();
        for lower in [Some(0.0), None] {
            let mut rows = Vec::new();
            let mut token: Option<String> = None;
            for _ in 0..2 {
                let mut page = PageRequest::new(NonZeroUsize::new(1).unwrap());
                if let Some(token) = &token {
                    page = page.with_page_token(token);
                }
                let mut scan = dataset.scan();
                scan.nearest("vec", &queries.value(query), 10)
                    .unwrap()
                    .distance_metric(metric)
                    .distance_range(lower, None)
                    .paginate(page);
                let stream = scan
                    .try_into_stream_with_metadata(MetadataRequest::new())
                    .await
                    .unwrap();
                let metadata = stream.metadata_handle();
                let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
                for batch in &batches {
                    let ids = batch["id"].as_primitive::<Int32Type>().values();
                    let distances = batch[DIST_COL].as_primitive::<Float32Type>().values();
                    rows.extend(ids.iter().copied().zip(distances.iter().copied()));
                }
                token = metadata.metadata().unwrap().next_page_token.clone();
            }
            pages.push(rows);
        }
        assert_eq!(pages[0], pages[1], "query={query}");
        assert_eq!(pages[0].len(), 2);
        assert_eq!(pages[0][0].0, query as i32);
        has_negative_distance |= pages[0][0].1 < 0.0;
    }
    assert!(has_negative_distance);
}

/// A dot distance can be negative, so a lower bound of zero does exclude rows.
#[tokio::test]
async fn test_rq_zero_lower_bound_excludes_negative_dot_distances() {
    let (dataset, queries) =
        near_duplicate_rq_dataset(IndexType::IvfRq, DistanceType::Dot, false, 2, 0.25).await;
    let mut scan = dataset.scan();
    scan.nearest("vec", &queries.value(0), 256)
        .unwrap()
        .distance_metric(DistanceType::Dot)
        .nprobes(2)
        .distance_range(Some(0.0), None)
        .project(&["id"])
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let distances = batch[DIST_COL].as_primitive::<Float32Type>().values();
    assert!(!distances.is_empty());
    assert!(distances.iter().all(|distance| *distance >= 0.0));
}

/// With unindexed rows, an unrefined search re-scores the index's candidates
/// exactly and applies the range to those exact distances, so the index has
/// to apply it on its own (doubled, for cosine SQ/PQ/RQ) scale.
#[rstest]
#[case::ivf_sq(IndexType::IvfSq)]
#[case::ivf_pq(IndexType::IvfPq)]
#[case::ivf_rq(IndexType::IvfRq)]
#[tokio::test]
async fn test_knn_with_unindexed_rows_applies_distance_range_to_exact_distances(
    #[case] index: IndexType,
) {
    const DIM: usize = 32;
    const ROWS_PER_GROUP: usize = 128;
    // Exact cosine distances of the three row groups. With the range below,
    // only the middle group is in range, and no group is in range on both
    // the exact and the doubled scale.
    const GROUP_DISTANCES: [f32; 3] = [0.1, 0.5, 1.5];
    let (lower, upper) = (0.4, 0.7);

    let mut seed: u64 = 42;
    let mut next_uniform = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    // The query is the first basis vector, so a unit row at cosine distance
    // `d` is `(1 - d) * e0` plus an orthogonal part of norm `sqrt(1 - (1 - d)^2)`.
    let mut values = Vec::with_capacity(GROUP_DISTANCES.len() * ROWS_PER_GROUP * DIM);
    for distance in GROUP_DISTANCES {
        for _ in 0..ROWS_PER_GROUP {
            let cos = 1.0 - (distance + 0.02 * next_uniform());
            let orthogonal: Vec<f32> = (1..DIM).map(|_| next_uniform()).collect();
            let norm = orthogonal.iter().map(|v| v * v).sum::<f32>().sqrt();
            let sin = (1.0 - cos * cos).sqrt();
            values.push(cos);
            values.extend(orthogonal.iter().map(|v| v / norm * sin));
        }
    }
    let mut query = vec![0.0; DIM];
    query[0] = 1.0;
    let far_row: Vec<f32> = query.iter().map(|v| -v).collect();

    let index_params = match index {
        IndexType::IvfSq => VectorIndexParams::with_ivf_sq_params(
            DistanceType::Cosine,
            IvfBuildParams::new(1),
            SQBuildParams::default(),
        ),
        IndexType::IvfRq => VectorIndexParams::ivf_rq(1, 4, DistanceType::Cosine),
        IndexType::IvfPq => {
            // A trained codebook can push in-range rows outside the ANN bounds
            // before exact re-scoring. Use the query as the centroid and store
            // rounded residuals for the near and middle groups in each subspace.
            // Rounding keeps scores approximate but bounds L2 error by sqrt(32)/128.
            const SUB_VECTORS: usize = 8;
            const WIDTH: usize = DIM / SUB_VECTORS;
            let centroid = FixedSizeListArray::try_new_from_values(
                Float32Array::from(query.clone()),
                DIM as i32,
            )
            .unwrap();
            let ivf = IvfBuildParams::try_with_centroids(1, Arc::new(centroid)).unwrap();
            let mut codebook = Vec::with_capacity(2 * ROWS_PER_GROUP * DIM);
            for start in (0..DIM).step_by(WIDTH) {
                for row in values.as_chunks::<DIM>().0.iter().take(2 * ROWS_PER_GROUP) {
                    for i in start..start + WIDTH {
                        let residual = row[i] - query[i];
                        codebook.push((residual * 64.0).round() / 64.0);
                    }
                }
            }
            let pq = PQBuildParams::with_codebook(
                SUB_VECTORS,
                8,
                Arc::new(Float32Array::from(codebook)),
            );
            VectorIndexParams::with_ivf_pq_params(DistanceType::Cosine, ivf, pq)
        }
        _ => unreachable!(),
    };

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "vec",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            DIM as i32,
        ),
        true,
    )]));
    let to_batch = |values: Vec<f32>| {
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(
                FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
                    .unwrap(),
            )],
        )
        .unwrap()
    };
    let tmp = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(to_batch(values))], schema.clone()),
        &tmp,
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(&["vec"], IndexType::Vector, None, &index_params, true)
        .await
        .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(to_batch(far_row))], schema.clone()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    let search = |use_index: bool| {
        let mut scan = dataset.scan();
        scan.nearest(
            "vec",
            &Float32Array::from(query.clone()),
            2 * ROWS_PER_GROUP,
        )
        .unwrap()
        .distance_metric(DistanceType::Cosine)
        .distance_range(Some(lower), Some(upper))
        .use_index(use_index)
        .with_row_id();
        async move { scan.try_into_batch().await.unwrap() }
    };
    let indexed = search(true).await;
    let flat = search(false).await;

    let distances = indexed[DIST_COL].as_primitive::<Float32Type>().values();
    assert!(!distances.is_empty(), "no rows within the exact range");
    for distance in distances {
        assert!(
            (lower..upper).contains(distance),
            "{distance} is outside [{lower}, {upper})"
        );
    }
    assert_eq!(batch_row_ids(&indexed), batch_row_ids(&flat));
    assert_eq!(
        distances,
        flat[DIST_COL].as_primitive::<Float32Type>().values()
    );
}

#[rstest]
#[case::rq4(RefinementIndex::Rq(4), true, false)]
#[case::rq8_exact(RefinementIndex::Rq(8), true, true)]
#[case::sq8_exact(RefinementIndex::Sq, true, true)]
#[case::sq8(RefinementIndex::Sq, true, false)]
#[case::hnsw_sq8(RefinementIndex::HnswSq, false, false)]
#[tokio::test]
async fn test_batch_knn_quantized_refinement_matches_single(
    #[case] index: RefinementIndex,
    #[case] shared: bool,
    #[case] exact_refine: bool,
) {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    index.build(&mut test_ds.dataset).await;
    let (queries, _) = batch_knn_two_queries();

    let mut scan = test_ds.dataset.scan();
    scan.nearest("vec", &queries, 10)
        .unwrap()
        .nprobes(2)
        .quantized_refine(40)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();

    if exact_refine {
        scan.refine(2);
    }
    let plan = scan.explain_plan(false).await.unwrap();
    assert_eq!(plan.contains("ANNIvfBatch"), shared, "{plan}");
    assert_eq!(
        plan.contains("BatchRefine"),
        shared && exact_refine,
        "{plan}"
    );
    assert!(plan.contains("quantized_refine_factor=40"), "{plan}");

    let uncached = {
        let mut dataset = test_ds.dataset.clone();
        dataset.index_cache = Arc::new(DSIndexCache(LanceCache::no_cache()));
        dataset
    };
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), queries.len() * 10);
    for i in 0..queries.len() {
        let mask = BooleanArray::from_iter(
            batch[QUERY_INDEX_COL]
                .as_primitive::<Int32Type>()
                .iter()
                .map(|value| value.map(|value| value == i as i32)),
        );
        let actual = arrow::compute::filter_record_batch(&batch, &mask).unwrap();
        let key = queries.value(i);
        let mut single = uncached.scan();
        single
            .nearest("vec", key.as_ref(), 10)
            .unwrap()
            .nprobes(2)
            .with_row_id()
            .project(&[ROW_ID])
            .unwrap();
        let mut exact = single.clone();
        exact.use_index(false);
        single.quantized_refine(40);
        if exact_refine {
            single.refine(2);
        }
        let single = single.try_into_batch().await.unwrap();
        assert_eq!(actual[ROW_ID].as_ref(), single[ROW_ID].as_ref());
        assert_eq!(actual[DIST_COL].as_ref(), single[DIST_COL].as_ref());
        let expected = batch_row_ids(&exact.try_into_batch().await.unwrap());
        let overlap = batch_row_ids(&actual)
            .iter()
            .filter(|id| expected.contains(id))
            .count();
        assert!(overlap >= 5, "recall={overlap}/10, index={index:?}");
    }
}

#[rstest]
#[case::rq4_cosine(RefinementIndex::Rq(4), DistanceType::Cosine, 2, false)]
#[case::rq8_dot(RefinementIndex::Rq(8), DistanceType::Dot, 1, false)]
#[case::sq8_cosine(RefinementIndex::Sq, DistanceType::Cosine, 7, true)]
#[tokio::test]
async fn test_batch_knn_quantized_refinement_bounded(
    #[case] index: RefinementIndex,
    #[case] metric: DistanceType,
    #[case] factor: u32,
    #[case] exact: bool,
) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    let dataset = &mut fixture.dataset;
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("idx".to_string()),
            &index.params(metric),
            true,
        )
        .await
        .unwrap();
    dataset.delete("i = 1 OR i = 81").await.unwrap();
    let (keys, _) = batch_knn_two_queries();
    let mut scan = dataset.scan();
    let (lower, upper) = match metric {
        DistanceType::Cosine => (Some(0.0), Some(0.1)),
        _ => (Some(-1e8), Some(-1.0)),
    };
    scan.nearest("vec", &keys, 5)
        .unwrap()
        .nprobes(2)
        .distance_range(lower, upper)
        .quantized_refine(factor)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    if exact {
        scan.refine(2);
    }
    if metric == DistanceType::Dot {
        scan.filter("i < 155").unwrap().prefilter(true);
    }
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ANNIvfBatch"), "{plan}");
    let mut independent = scan.clone();
    independent.with_fragments(dataset.fragments().to_vec());
    let expected = independent.try_into_batch().await.unwrap();
    assert!(expected.num_rows() > 0);
    assert_eq!(scan.try_into_batch().await.unwrap(), expected);
}

#[rstest]
#[case::rq_fast_then_accurate(RefinementIndex::Rq(4), None)]
#[case::rq_bounded(RefinementIndex::Rq(8), Some(5_000_000.0))]
#[case::sq8(RefinementIndex::Sq, None)]
#[tokio::test]
async fn test_batch_knn_quantized_refinement_prepares_segment_ownership_once(
    #[case] index: RefinementIndex,
    #[case] upper: Option<f32>,
    #[values(false, true)] stable_ids: bool,
) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, stable_ids)
        .await
        .unwrap();
    index.build(&mut fixture.dataset).await;
    fixture.append_data_with_range(400, 480).await.unwrap();
    let dataset = &mut fixture.dataset;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    dataset.delete("i = 1 OR i = 401").await.unwrap();
    let segments = dataset.load_indices_by_name("idx").await.unwrap();
    assert!(segments.len() > 1);
    dataset.index_cache = Arc::new(DSIndexCache(LanceCache::no_cache()));

    let (keys, values) = batch_knn_two_queries();
    let configure = |key: &dyn Array, filter: &str| {
        let mut scan = dataset.scan();
        scan.nearest("vec", key, 5)
            .unwrap()
            .nprobes(2)
            .quantized_refine(4)
            .distance_range(None, upper)
            .filter(filter)
            .unwrap()
            .prefilter(true)
            .with_row_id()
            .project(&[ROW_ID])
            .unwrap();
        scan
    };
    let scan = configure(&keys, "i % 3 != 0");
    let analyzed = scan.analyze_plan().await.unwrap();
    let batch = analyzed
        .lines()
        .find(|line| line.contains("ANNIvfBatch"))
        .unwrap();
    assert!(
        batch.contains(&format!(
            "quantized_segment_ownership_checks={}",
            segments.len()
        )),
        "{analyzed}"
    );
    let actual = scan.try_into_batch().await.unwrap();
    for index in 0..keys.len() {
        let mask = BooleanArray::from_iter(
            actual[QUERY_INDEX_COL]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .map(|&id| Some(id == index as i32)),
        );
        let actual = arrow::compute::filter_record_batch(&actual, &mask).unwrap();
        let expected = configure(keys.value(index).as_ref(), "i % 3 != 0")
            .try_into_batch()
            .await
            .unwrap();
        assert!(expected.num_rows() > 0);
        assert_eq!(batch_row_ids(&actual), batch_row_ids(&expected));
        let score_bits = |batch: &RecordBatch| {
            batch[DIST_COL]
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .map(|distance| distance.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(score_bits(&actual), score_bits(&expected));
    }

    let keys_many = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..129).flat_map(|i| {
            let start = (i % 2) * 32;
            values[start..start + 32].iter().copied()
        })),
        32,
    )
    .unwrap();
    let configure_exact = |key: &dyn Array, filter: &str| {
        let mut scan = configure(key, filter);
        scan.refine(2).project(&["vec"]).unwrap();
        scan
    };
    let stats = Arc::new(Mutex::new(ExecutionSummaryCounts::default()));
    let scan_filtered = |filter: &str| {
        let mut scan = configure_exact(&keys_many, filter);
        let captured = stats.clone();
        scan.scan_stats_callback(Arc::new(move |summary| {
            *captured.lock().unwrap() = summary.clone();
        }));
        scan
    };

    let scan = scan_filtered("i < 0");
    let analyzed = scan.analyze_plan().await.unwrap();
    let batch = analyzed
        .lines()
        .find(|line| line.contains("ANNIvfBatch"))
        .unwrap();
    assert!(
        batch.contains(&format!("index_segments_skipped={}", segments.len())),
        "{analyzed}"
    );
    let empty = scan.try_into_batch().await.unwrap();
    assert_eq!(empty.num_rows(), 0);
    {
        let stats = stats.lock().unwrap();
        assert_eq!(stats.parts_loaded, 0);
        assert_eq!(
            stats
                .all_counts
                .get("partitions_searched")
                .copied()
                .unwrap_or(0),
            0
        );
        assert_eq!(
            stats.all_counts.get("index_segments_skipped"),
            Some(&segments.len())
        );
    }

    let filter = "i < 400";
    let scan = scan_filtered(filter);
    let analyzed = scan.analyze_plan().await.unwrap();
    let batch = analyzed
        .lines()
        .find(|line| line.contains("ANNIvfBatch"))
        .unwrap();
    assert!(batch.contains("index_segments_skipped=1"), "{analyzed}");
    let actual = scan.try_into_batch().await.unwrap();
    assert_eq!(actual.schema(), empty.schema());
    assert!(empty.schema().field_with_name("vec").is_ok());
    {
        let stats = stats.lock().unwrap();
        assert_eq!(stats.all_counts.get("partitions_searched"), Some(&4));
        assert_eq!(stats.all_counts.get("index_segments_skipped"), Some(&1));
    }

    let first = configure_exact(keys.value(0).as_ref(), filter)
        .try_into_batch()
        .await
        .unwrap();
    let second = configure_exact(keys.value(1).as_ref(), filter)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(actual.num_rows(), 129 * 5);
    for (i, expected) in [&first, &second].into_iter().cycle().take(129).enumerate() {
        let slice = actual.slice(i * 5, 5);
        assert_eq!(
            slice[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
            &[i as i32; 5]
        );
        for column in [ROW_ID, "vec"] {
            assert_eq!(slice[column].as_ref(), expected[column].as_ref());
        }
        let actual_scores = slice[DIST_COL].as_primitive::<Float32Type>();
        let expected_scores = expected[DIST_COL].as_primitive::<Float32Type>();
        assert!(
            actual_scores
                .values()
                .iter()
                .zip(expected_scores.values())
                .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
        );
    }
}

#[rstest]
#[tokio::test]
async fn test_batch_knn_quantized_refinement_routes_spread_queries(
    #[values(false, true)] has_filter: bool,
    #[values(false, true)] repeats_spread: bool,
) {
    const DIM: i32 = 32;
    const PARTITIONS: usize = 129;
    const ROWS_PER_PARTITION: usize = 6;

    let vectors = |rows_per_partition| {
        FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter_values((0..PARTITIONS).flat_map(|partition| {
                (0..rows_per_partition).flat_map(move |row| {
                    std::iter::repeat_n((partition * 64 + row) as f32, DIM as usize)
                })
            })),
            DIM,
        )
        .unwrap()
    };
    let centers = vectors(1);
    let keys = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..PARTITIONS).flat_map(|partition| {
            let partition = if repeats_spread && partition < 120 {
                partition % 32
            } else {
                partition.min(120)
            };
            std::iter::repeat_n((partition * 64) as f32, DIM as usize)
        })),
        DIM,
    )
    .unwrap();
    let vectors = Arc::new(vectors(ROWS_PER_PARTITION));
    let vector_field = Arc::new(ArrowField::new("vec", vectors.data_type().clone(), true));
    let inner = StructArray::new(vec![vector_field].into(), vec![vectors], None);
    let inner_field = Arc::new(
        ArrowField::new("inner", inner.data_type().clone(), true)
            .with_metadata(HashMap::from([("role".into(), "embedding".into())])),
    );
    let payload = StructArray::new(vec![inner_field].into(), vec![Arc::new(inner)], None);
    let data = RecordBatch::try_from_iter([
        ("payload", Arc::new(payload) as ArrayRef),
        (
            "selected",
            Arc::new(Int32Array::from(vec![1; PARTITIONS * ROWS_PER_PARTITION])) as ArrayRef,
        ),
    ])
    .unwrap();
    let path = TempStrDir::default();
    let schema = data.schema();
    let mut dataset = Dataset::write(RecordBatchIterator::new([Ok(data)], schema), &path, None)
        .await
        .unwrap();
    let ivf = IvfBuildParams::try_with_centroids(PARTITIONS, Arc::new(centers)).unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        ivf,
        RQBuildParams::with_rotation_type(4, RQRotationType::Fast),
    );
    dataset
        .create_index(
            &["payload.inner.vec"],
            IndexType::Vector,
            None,
            &params,
            true,
        )
        .await
        .unwrap();
    if has_filter {
        dataset
            .create_index(
                &["selected"],
                IndexType::Bitmap,
                Some("routing_bitmap".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
                true,
            )
            .await
            .unwrap();
    }

    let configure = |dataset: &Dataset, keys: &dyn Array, has_filter: bool| {
        let mut scan = dataset.scan();
        // Force multiple chunks without requiring large partitions.
        scan.nearest("payload.inner.vec", keys, 200)
            .unwrap()
            .nprobes(1)
            .quantized_refine(16)
            .refine(1)
            .with_row_id()
            .project(&["payload"])
            .unwrap();
        if has_filter {
            scan.filter("selected = 1").unwrap().prefilter(true);
        }
        scan
    };
    let dataset = Dataset::open(&path).await.unwrap();
    let stats = Arc::new(Mutex::new(ExecutionSummaryCounts::default()));
    let mut scan = configure(&dataset, &keys, has_filter);
    let captured = stats.clone();
    scan.scan_stats_callback(Arc::new(move |summary| {
        *captured.lock().unwrap() = summary.clone()
    }));
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("exact_routes=shared,independent"), "{plan}");
    fn refinement_io(node: &dyn ExecutionPlan) -> Option<[usize; 3]> {
        if node.name() == "BatchRefineExec" {
            let metrics = node.metrics().unwrap();
            return Some(
                [IOPS_METRIC, REQUESTS_METRIC, BYTES_READ_METRIC]
                    .map(|name| metrics.sum_by_name(name).unwrap().as_usize()),
            );
        }
        node.children()
            .into_iter()
            .find_map(|child| refinement_io(child.as_ref()))
    }
    let execute_with_accounting = async |scan: &Scanner| {
        let plan = scan.create_plan().await.unwrap();
        let stream = execute_plan(plan.clone(), scan.execution_options()).unwrap();
        let schema = stream.schema();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let exact = refinement_io(plan.as_ref()).unwrap();
        assert!(exact.iter().all(|total| *total > 0));
        let mut ann = ExecutionSummaryCounts::default();
        collect_execution_metrics(find_ann_ivf_batch_exec(plan.as_ref()).unwrap(), &mut ann);
        let reported = stats.lock().unwrap();
        assert_eq!(
            [reported.iops, reported.requests, reported.bytes_read],
            [
                ann.iops + exact[0],
                ann.requests + exact[1],
                ann.bytes_read + exact[2]
            ]
        );
        (concat_batches(&schema, &batches).unwrap(), ann)
    };
    let (result, cold_ann) = execute_with_accounting(&scan).await;
    assert!(cold_ann.iops > 0);
    assert_eq!(result.num_rows(), PARTITIONS * ROWS_PER_PARTITION);
    let cold = stats.lock().unwrap().clone();
    let count =
        |stats: &ExecutionSummaryCounts, name| stats.all_counts.get(name).copied().unwrap_or(0);
    let has_parallel_workers = get_num_compute_intensive_cpus() > 1;
    assert_eq!(
        count(&cold, "quantized_independent_chunks") > 0,
        has_parallel_workers
    );
    assert!(count(&cold, "quantized_shared_chunks") > 0);
    assert_eq!(
        count(&cold, "refine_row_stream_takes") > 0,
        has_parallel_workers
    );
    assert_eq!(
        count(&cold, "quantized_cached_spread_chunks") > 0,
        has_parallel_workers && repeats_spread
    );
    assert_eq!(
        count(&cold, "quantized_prefilter_preparations"),
        usize::from(has_filter)
    );

    let (fully_warm, warm_ann) = execute_with_accounting(&scan).await;
    assert_eq!(
        [warm_ann.iops, warm_ann.requests, warm_ann.bytes_read],
        [0; 3]
    );
    assert_eq!(fully_warm, result);
    let warm = stats.lock().unwrap().clone();
    assert_eq!(
        count(&warm, "quantized_independent_chunks") > 0,
        has_parallel_workers
    );
    assert_eq!(
        count(&warm, "refine_row_stream_takes") > 0,
        has_parallel_workers
    );
    assert!(count(&warm, "quantized_shared_chunks") > 0);
    assert_eq!(
        count(&warm, "refine_shared_winner_gathers"),
        count(&warm, "quantized_shared_chunks")
    );
    assert_eq!(warm.parts_loaded, 0);
    assert_eq!(
        count(&warm, "quantized_prefilter_preparations"),
        usize::from(has_filter)
    );

    if !repeats_spread && has_parallel_workers {
        let plan = scan.create_plan().await.unwrap();
        let mut stream = execute_plan(plan.clone(), scan.execution_options()).unwrap();
        let first = stream.try_next().await.unwrap().unwrap();
        assert!(first.num_rows() < fully_warm.num_rows());
        assert_eq!(first, fully_warm.slice(0, first.num_rows()));
        drop(stream);
        let mut cancelled = ExecutionSummaryCounts::default();
        collect_execution_metrics(
            find_ann_ivf_batch_exec(plan.as_ref()).unwrap(),
            &mut cancelled,
        );
        assert_eq!(count(&cancelled, "quantized_independent_chunks"), 1);
        assert_eq!(count(&cancelled, "quantized_shared_chunks"), 0);
    }

    let partially_warm = Dataset::open(&path).await.unwrap();
    let mut primer = configure(&partially_warm, &keys.slice(0, 1), false);
    let captured = stats.clone();
    primer.scan_stats_callback(Arc::new(move |summary| {
        *captured.lock().unwrap() = summary.clone();
    }));
    primer.try_into_batch().await.unwrap();
    assert_eq!(stats.lock().unwrap().parts_loaded, 1);
    let mut scan = configure(&partially_warm, &keys, has_filter);
    let captured = stats.clone();
    scan.scan_stats_callback(Arc::new(move |summary| {
        *captured.lock().unwrap() = summary.clone()
    }));
    assert_eq!(scan.try_into_batch().await.unwrap(), result);
    let partial = stats.lock().unwrap().clone();
    assert!(partial.parts_loaded < cold.parts_loaded);
    if has_parallel_workers {
        assert_eq!(
            count(&partial, "quantized_probe_cache_misses") + 1,
            count(&cold, "quantized_probe_cache_misses")
        );
    }
    assert_eq!(
        count(&partial, "quantized_independent_chunks"),
        count(&cold, "quantized_independent_chunks")
    );
    let mut independent = configure(&partially_warm, &keys, has_filter);
    independent.query_parallelism(1);
    assert_eq!(independent.try_into_batch().await.unwrap(), result);

    let mut scan = configure(&dataset, &keys, has_filter);
    let captured = stats.clone();
    scan.scan_stats_callback(Arc::new(move |summary| {
        *captured.lock().unwrap() = summary.clone();
    }));
    let stream = scan
        .try_into_dfstream(LanceExecutionOptions {
            target_partition: Some(1),
            ..Default::default()
        })
        .await
        .unwrap();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    assert_eq!(concat_batches(&result.schema(), &batches).unwrap(), result);
    assert_eq!(
        count(&stats.lock().unwrap(), "quantized_independent_chunks"),
        0
    );

    if !repeats_spread {
        let overlap = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0; PARTITIONS * DIM as usize]),
            DIM,
        )
        .unwrap();
        let mut scan = configure(&dataset, &overlap, has_filter);
        let captured = stats.clone();
        scan.scan_stats_callback(Arc::new(move |summary| {
            *captured.lock().unwrap() = summary.clone();
        }));
        let (actual, overlap_ann) = execute_with_accounting(&scan).await;
        assert_eq!(overlap_ann.iops, 0);
        let warm_overlap = stats.lock().unwrap().clone();
        assert_eq!(warm_overlap.parts_loaded, 0);
        assert_eq!(count(&warm_overlap, "quantized_independent_chunks"), 0);
        let shared = count(&warm_overlap, "quantized_shared_chunks");
        assert!(shared > 0);
        assert_eq!(count(&warm_overlap, "refine_shared_winner_gathers"), shared);
        assert_eq!(actual.num_rows(), PARTITIONS * ROWS_PER_PARTITION);
        let expected = result.slice(0, ROWS_PER_PARTITION);
        for query in 0..PARTITIONS {
            let rows = actual.slice(query * ROWS_PER_PARTITION, ROWS_PER_PARTITION);
            assert_eq!(
                rows[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
                &[query as i32; ROWS_PER_PARTITION]
            );
            for name in [ROW_ID, DIST_COL, "payload"] {
                assert_eq!(
                    rows[name].as_ref(),
                    expected[name].as_ref(),
                    "query {query}, column {name}"
                );
            }
        }
    }

    if !has_filter {
        let cancelled = Dataset::open(&path).await.unwrap();
        let mut stream = configure(&cancelled, &keys, false)
            .try_into_stream()
            .await
            .unwrap();
        let first = stream.try_next().await.unwrap().unwrap();
        assert!(first.num_rows() < result.num_rows());
        drop(stream);

        let mut tail = configure(&cancelled, &keys.slice(120, 1), false);
        let captured = stats.clone();
        tail.scan_stats_callback(Arc::new(move |summary| {
            *captured.lock().unwrap() = summary.clone();
        }));
        assert_eq!(
            tail.try_into_batch().await.unwrap().num_rows(),
            ROWS_PER_PARTITION
        );
        assert_eq!(stats.lock().unwrap().parts_loaded, 1);
    }

    if has_filter {
        let broken = Dataset::open(&path).await.unwrap();
        let indices = broken.load_indices_by_name("routing_bitmap").await.unwrap();
        assert_eq!(indices.len(), 1);
        broken
            .table_state
            .storage
            .delete(
                &broken
                    .indices_dir()
                    .join(indices[0].uuid.to_string())
                    .join(lance_index::scalar::bitmap::BITMAP_LOOKUP_NAME),
            )
            .await
            .unwrap();
        let scan = configure(&broken, &keys, true);
        assert!(
            scan.explain_plan(false)
                .await
                .unwrap()
                .contains("ScalarIndexQuery")
        );
        let error = scan.try_into_batch().await.unwrap_err();
        assert!(error.to_string().contains("bitmap"), "{error}");
    }
}

#[rstest]
#[case::automatic(0)]
#[case::sequential(1)]
#[case::explicit_width(2)]
#[case::all_cores(-1)]
#[tokio::test]
async fn test_batch_knn_quantized_refinement_query_parallelism(
    #[case] parallelism: i32,
    #[values(1, 2)] query_count: usize,
) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    RefinementIndex::Sq.build(&mut fixture.dataset).await;
    let dataset = &fixture.dataset;
    let (keys, _) = batch_knn_two_queries();
    let keys = keys.slice(0, query_count);
    let mut scan = dataset.scan();
    scan.nearest("vec", &keys, 5)
        .unwrap()
        .nprobes(2)
        .quantized_refine(2)
        .query_parallelism(parallelism)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert_eq!(plan.contains("ANNIvfBatch"), parallelism == 0, "{plan}");
    let mut independent = scan.clone();
    independent.with_fragments(dataset.fragments().to_vec());
    let expected = independent.try_into_batch().await.unwrap();
    assert_eq!(expected.num_rows(), query_count * 5);
    assert_eq!(scan.try_into_batch().await.unwrap(), expected);
}

#[tokio::test(flavor = "current_thread")]
async fn test_batch_knn_quantized_refinement_mixes_hits_and_misses() {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    RefinementIndex::Rq(4).build(&mut fixture.dataset).await;
    let dataset = &fixture.dataset;
    let (keys, _) = batch_knn_two_queries();
    let configure = |key: &dyn Array| {
        let mut scan = dataset.scan();
        scan.nearest("vec", key, 5)
            .unwrap()
            .nprobes(2)
            .quantized_refine(2)
            .with_row_id()
            .project(&[ROW_ID])
            .unwrap();
        scan
    };
    configure(keys.value(0).as_ref())
        .try_into_batch()
        .await
        .unwrap();
    let before = refinement_cache_activity(dataset).await;
    let scan = configure(&keys);
    let first = scan.try_into_batch().await.unwrap();
    let mixed = refinement_cache_activity(dataset).await;
    assert_eq!(mixed.hits - before.hits, 2);
    assert_eq!(mixed.misses - before.misses, 2);
    assert_eq!(scan.try_into_batch().await.unwrap(), first);
    let warm = refinement_cache_activity(dataset).await;
    assert_eq!(warm.hits - mixed.hits, 4);
    assert_eq!(warm.misses, mixed.misses);

    dataset.index_cache.clear().await;
    let cold = refinement_cache_activity(dataset).await;
    assert_eq!(scan.try_into_batch().await.unwrap(), first);
    assert_eq!(
        refinement_cache_activity(dataset).await.misses - cold.misses,
        4
    );
}

#[rstest]
#[case::adaptive(false, false)]
#[case::partial(true, false)]
#[case::fast_partial(true, true)]
#[tokio::test]
async fn test_batch_knn_quantized_refinement_fallback(
    #[case] partial: bool,
    #[case] fast_search: bool,
) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    RefinementIndex::Sq.build(&mut fixture.dataset).await;
    if partial {
        fixture.append_new_data().await.unwrap();
    }
    let (keys, _) = batch_knn_two_queries();
    let configure = |key: &dyn Array| {
        let mut scan = fixture.dataset.scan();
        scan.nearest("vec", key, 5)
            .unwrap()
            .quantized_refine(2)
            .with_row_id();
        if partial {
            scan.nprobes(2);
        }
        if fast_search {
            scan.fast_search();
        }
        scan
    };
    let scan = configure(&keys);
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(!plan.contains("ANNIvfBatch"), "{plan}");
    assert!(plan.contains("quantized_refine_factor=2"), "{plan}");
    assert_eq!(
        plan.contains("KNNVectorDistance: queries=2"),
        partial && !fast_search,
        "{plan}"
    );
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 10);
    for i in 0..keys.len() {
        let single = configure(keys.value(i).as_ref())
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            batch_ids_and_dist_bits(&batch.slice(i * 5, 5)),
            batch_ids_and_dist_bits(&single)
        );
    }
}

#[tokio::test]
async fn test_batch_knn_quantized_refinement_shares_partition_reads() {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    RefinementIndex::Sq.build(&mut fixture.dataset).await;
    fixture.dataset.index_cache = Arc::new(DSIndexCache(LanceCache::no_cache()));

    let keys = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..32).chain(2400..2432).map(|value| value as f32)),
        32,
    )
    .unwrap();
    let mut scan = fixture.dataset.scan();
    scan.nearest("vec", &keys, 4)
        .unwrap()
        .nprobes(2)
        .quantized_refine(3)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    let stats = Arc::new(Mutex::new(ExecutionSummaryCounts::default()));
    let captured = stats.clone();
    scan.scan_stats_callback(Arc::new(move |summary| {
        *captured.lock().unwrap() = summary.clone();
    }));
    let mut independent = scan.clone();
    independent.with_fragments(fixture.dataset.fragments().to_vec());
    let expected = independent.try_into_batch().await.unwrap();
    let independent_loads = stats.lock().unwrap().parts_loaded;
    assert_eq!(independent_loads, 4);
    let ids = batch_row_ids(&expected);
    assert!(ids[..4].iter().all(|id| !ids[4..].contains(id)));

    // There are no original vectors available on the shared, cold path.
    for fragment in fixture.dataset.fragments().iter() {
        for file in &fragment.files {
            fixture
                .dataset
                .table_state
                .storage
                .delete(&fixture.dataset.data_dir().join(file.path.as_str()))
                .await
                .unwrap();
        }
    }
    assert_eq!(scan.try_into_batch().await.unwrap(), expected);
    assert_eq!(stats.lock().unwrap().parts_loaded, 2);
}

#[rstest]
#[case::vector_only(false, Some(&["vec"][..]), false)]
#[case::default_projection(false, None, false)]
#[case::nested_and_sibling(true, Some(&["payload"][..]), false)]
#[case::empty(false, Some(&["vec"][..]), true)]
#[tokio::test]
async fn test_batch_knn_quantized_refinement_retains_projected_vectors(
    #[case] nested: bool,
    #[case] projection: Option<&[&str]>,
    #[case] empty: bool,
) {
    let (_directory, mut dataset, column) = if nested {
        let (directory, dataset) = nested_vector_test_dataset(32, true).await;
        (directory, dataset, "payload.inner.vec")
    } else {
        let fixture = TestVectorDataset::new(LanceFileVersion::Stable, true)
            .await
            .unwrap();
        (fixture.tmp_dir, fixture.dataset, "vec")
    };
    dataset
        .create_index(
            &[column],
            IndexType::Vector,
            Some("idx".to_string()),
            &RefinementIndex::Sq.params(DistanceType::L2),
            true,
        )
        .await
        .unwrap();

    let (keys, _) = batch_knn_two_queries();
    let mut coarse = dataset.scan();
    coarse
        .nearest(column, &keys, 6)
        .unwrap()
        .nprobes(2)
        .quantized_refine(2)
        .distance_range(None, empty.then_some(-1.0))
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    let candidates = coarse.try_into_batch().await.unwrap();
    let unique = batch_row_ids(&candidates)
        .into_iter()
        .collect::<BTreeSet<_>>()
        .len();

    let mut scan = dataset.scan();
    scan.nearest(column, &keys, 3)
        .unwrap()
        .nprobes(2)
        .quantized_refine(2)
        .refine(2)
        .distance_range(None, empty.then_some(-1.0))
        .with_row_id();
    if let Some(projection) = projection {
        scan.project(projection).unwrap();
    }
    let analyzed = scan.analyze_plan().await.unwrap();
    let refine = analyzed
        .lines()
        .find(|line| line.contains("BatchRefine:"))
        .unwrap();
    assert!(
        refine.contains(&format!("refine_vectors_read={unique}")),
        "{analyzed}"
    );
    assert!(
        refine.contains(&format!("refine_read_batches={}", usize::from(unique != 0))),
        "{analyzed}"
    );
    let takes = analyzed
        .lines()
        .filter(|line| line.contains("source=stream") || line.contains("Take:"))
        .collect::<Vec<_>>();
    if nested {
        assert_eq!(takes.len(), 1, "{analyzed}");
        assert!(
            takes[0].contains("projection=[payload.inner.sibling], source=stream(_rowid)"),
            "{analyzed}"
        );
    } else if projection.is_some() {
        assert!(takes.is_empty(), "{analyzed}");
    }
    let mut independent = scan.clone();
    independent.query_parallelism(1);
    let expected = independent.try_into_batch().await.unwrap();
    let actual = scan.try_into_batch().await.unwrap();
    assert_eq!(actual, expected);
    assert_eq!(actual.num_rows(), if empty { 0 } else { 6 });
    if nested {
        assert_eq!(
            actual.schema().field_with_name("payload").unwrap(),
            &ArrowField::from(dataset.schema().field("payload").unwrap())
        );
        let payload = actual["payload"].as_struct();
        let inner = payload.column_by_name("inner").unwrap().as_struct();
        assert_eq!(payload.fields()[0].metadata()["role"], "embedding");
        let vectors = inner.column_by_name("vec").unwrap().as_fixed_size_list();
        let siblings = inner
            .column_by_name("sibling")
            .unwrap()
            .as_primitive::<Int32Type>();
        let query_indices = actual[QUERY_INDEX_COL].as_primitive::<Int32Type>();
        let distances = actual[DIST_COL].as_primitive::<Float32Type>();
        let row_ids = actual[ROW_ID].as_primitive::<UInt64Type>();
        for row in 0..actual.num_rows() {
            let sibling = siblings.value(row);
            assert_eq!(sibling as u64, row_ids.value(row));
            let vector = vectors.value(row);
            let vector = vector.as_primitive::<Float32Type>();
            let start = (sibling % 80) * 32;
            assert!(
                vector
                    .values()
                    .iter()
                    .copied()
                    .eq((start..start + 32).map(|v| v as f32))
            );
            let key = keys.value(query_indices.value(row) as usize);
            let key = key.as_primitive::<Float32Type>();
            let distance: f32 = key
                .values()
                .iter()
                .zip(vector.values())
                .map(|(q, v)| (q - v).powi(2))
                .sum();
            assert_eq!(distances.value(row), distance);
        }
    }
}

#[rstest]
#[case::quantized(false)]
#[case::exact(true)]
#[tokio::test]
async fn test_batch_knn_quantized_refinement_streams_query_chunks(
    #[case] exact: bool,
    #[values(false, true)] has_spread_probes: bool,
) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    RefinementIndex::Sq.build(&mut fixture.dataset).await;
    let query_vectors = [0..32, 2400..2432, 32..64];
    let query_indices = (0..128)
        .map(|index| usize::from(has_spread_probes) * (index % 2))
        .chain([2])
        .collect::<Vec<_>>();
    let keys = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values(
            query_indices
                .iter()
                .flat_map(|&index| query_vectors[index].clone().map(|value| value as f32)),
        ),
        32,
    )
    .unwrap();
    let dataset = &fixture.dataset;
    let configure = |key: &dyn Array| {
        let mut scan = dataset.scan();
        scan.nearest("vec", key, 3)
            .unwrap()
            .nprobes(1)
            .quantized_refine(1)
            .with_row_id()
            .project(&[ROW_ID])
            .unwrap();
        if exact {
            scan.refine(2);
        }
        scan
    };
    let scan = configure(&keys);
    let before = refinement_cache_activity(dataset).await;
    let mut stream = scan.try_into_stream().await.unwrap();
    let first = stream.try_next().await.unwrap().unwrap();
    assert_eq!(first.num_rows(), 128 * 3);
    drop(stream);
    // Dropping the stream after one chunk must leave the later query unscored.
    assert_eq!(
        refinement_cache_activity(dataset).await.misses - before.misses,
        1 + u64::from(has_spread_probes)
    );

    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 129 * 3);
    let mut independent = Vec::with_capacity(query_vectors.len());
    for vector in query_vectors {
        let key = Float32Array::from_iter_values(vector.map(|value| value as f32));
        independent.push(configure(&key).try_into_batch().await.unwrap());
    }
    for (row, index) in query_indices.into_iter().enumerate() {
        let actual = batch.slice(row * 3, 3);
        assert_eq!(
            actual[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
            &[row as i32; 3]
        );
        let expected = &independent[index];
        assert_eq!(actual[ROW_ID].as_ref(), expected[ROW_ID].as_ref());
        let actual_scores = actual[DIST_COL].as_primitive::<Float32Type>();
        let expected_scores = expected[DIST_COL].as_primitive::<Float32Type>();
        assert!(
            actual_scores
                .values()
                .iter()
                .zip(expected_scores.values())
                .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
        );
    }
}

/// An in-place vector update (`update_columns` + `Operation::Update`) prunes the
/// fragment from the old segment's bitmap while that segment still physically
/// holds the pre-update vector, and `optimize_indices(append)` indexes the fresh
/// vector in a new delta. Like the single-query path, the batch node must apply
/// each segment's ownership so the stale copy is neither returned nor counted.
#[rstest]
#[case::fixed_nprobes(Some(2))]
#[case::adaptive_nprobes(None)]
#[tokio::test]
async fn test_batch_knn_skips_rows_owned_by_newer_delta(
    #[case] nprobes: Option<usize>,
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    use crate::dataset::transaction::{Operation, UpdateMode, UpdatedFragmentOffsets};
    use arrow_array::{RecordBatchReader, UInt64Array};

    const DIM: usize = 8;
    const BULK_ROWS: usize = 1000;
    const UPDATED_ID: u32 = 10_000;
    const STALE_VALUE: f32 = 10.0;
    const FRESH_VALUE: f32 = -10.0;
    let k = 5;

    let test_dir = TempStrDir::default();
    let test_uri = test_dir.as_str();
    let vector_type = DataType::FixedSizeList(
        Arc::new(ArrowField::new("item", DataType::Float32, true)),
        DIM as i32,
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::UInt32, false),
        ArrowField::new("vec", vector_type.clone(), true),
    ]));
    let constant_vector = |value: f32| {
        FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter_values(std::iter::repeat_n(value, DIM)),
            DIM as i32,
        )
        .unwrap()
    };

    let bulk = lance_testing::datagen::generate_random_array_with_seed::<Float32Type>(
        BULK_ROWS * DIM,
        [7; 32],
    );
    let bulk_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from_iter_values(0..BULK_ROWS as u32)),
            Arc::new(FixedSizeListArray::try_new_from_values(bulk, DIM as i32).unwrap()),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(bulk_batch)], schema.clone()),
        test_uri,
        Some(WriteParams {
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let stale_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from_iter_values([UPDATED_ID])),
            Arc::new(constant_vector(STALE_VALUE)),
        ],
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(stale_batch)], schema.clone()),
            None,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("idx".into()),
            &VectorIndexParams::ivf_flat(4, MetricType::L2),
            true,
        )
        .await
        .unwrap();

    let mut fragment = dataset.get_fragment(1).unwrap();
    let mut fragment_scan = fragment.scan();
    fragment_scan.with_row_id();
    let updated_row_id = fragment_scan.try_into_batch().await.unwrap()[ROW_ID]
        .as_primitive::<UInt64Type>()
        .value(0);
    let update_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(ROW_ID, DataType::UInt64, false),
        ArrowField::new("vec", vector_type, true),
    ]));
    let update_batch = RecordBatch::try_new(
        update_schema.clone(),
        vec![
            Arc::new(UInt64Array::from_iter_values([updated_row_id])),
            Arc::new(constant_vector(FRESH_VALUE)),
        ],
    )
    .unwrap();
    let right_stream: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
        vec![Ok(update_batch)],
        update_schema,
    ));
    let updated = fragment
        .update_columns_with_offsets(right_stream, ROW_ID, ROW_ID)
        .await
        .unwrap();
    let updated_fragment_id = updated.fragment.id;
    let mut dataset = Dataset::commit(
        test_uri,
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![updated.fragment],
            new_fragments: vec![],
            fields_modified: updated.fields_modified,
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(HashMap::from([(
                updated_fragment_id,
                updated.matched_offsets,
            )]))),
        },
        Some(dataset.version().version),
        None,
        None,
        Default::default(),
        true,
    )
    .await
    .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(dataset.load_indices_by_name("idx").await.unwrap().len(), 2);

    // Query 0 sits on the stale value, query 1 on the fresh one.
    let query_values: Vec<f32> = [STALE_VALUE, FRESH_VALUE]
        .iter()
        .flat_map(|&value| std::iter::repeat_n(value, DIM))
        .collect();
    let queries = FixedSizeListArray::try_new_from_values(
        Float32Array::from(query_values.clone()),
        DIM as i32,
    )
    .unwrap();
    let configure = |scan: &mut Scanner, query: &dyn Array| {
        scan.nearest("vec", query, k).unwrap();
        match nprobes {
            Some(nprobes) => {
                scan.nprobes(nprobes);
            }
            None => {
                scan.minimum_nprobes(1);
            }
        }
        scan.project(&["id"]).unwrap();
    };

    let mut scan = dataset.scan();
    configure(&mut scan, &queries);
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ANNIvfBatch"), "got:\n{plan}");
    let batch = scan.try_into_batch().await.unwrap();
    for query_index in 0..2 {
        let query =
            Float32Array::from(query_values[query_index * DIM..(query_index + 1) * DIM].to_vec());
        let mut single_scan = dataset.scan();
        configure(&mut single_scan, &query);
        let single = single_scan.try_into_batch().await.unwrap();
        let mask = BooleanArray::from_iter(
            batch[QUERY_INDEX_COL]
                .as_primitive::<Int32Type>()
                .iter()
                .map(|value| value.map(|value| value == query_index as i32)),
        );
        let batch_rows = arrow::compute::filter_record_batch(&batch, &mask).unwrap();
        let ids = batch_rows["id"].as_primitive::<UInt32Type>().values();
        assert_eq!(
            ids.iter().filter(|&&id| id == UPDATED_ID).count(),
            usize::from(query_index == 1),
            "query {query_index}: the updated row must appear once, with its fresh vector only; ids {ids:?}"
        );
        assert_eq!(batch_rows.num_rows(), k);
        assert_eq!(
            batch_rows[DIST_COL].as_primitive::<Float32Type>().values(),
            single[DIST_COL].as_primitive::<Float32Type>().values(),
            "query {query_index}: batch distances must match single-query"
        );
    }
}

/// A column can carry more than one vector index. The query's metric has to
/// take part in selecting which index answers, not merely veto the first one
/// keyed on the column: a cosine query on a column holding both an L2 and a
/// cosine index must reach the cosine index instead of brute-forcing.
/// Regression test for https://github.com/lance-format/lance/issues/9873
#[tokio::test]
async fn test_knn_selects_index_matching_requested_metric() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, true)
        .await
        .unwrap();
    // Two indices on the same `vec` column: L2 created first, cosine second.
    test_ds
        .make_named_vector_index_with_metric("idx_l2", MetricType::L2)
        .await
        .unwrap();
    test_ds
        .make_named_vector_index_with_metric("idx_cos", MetricType::Cosine)
        .await
        .unwrap();

    let dataset = &test_ds.dataset;
    let key: Float32Array = (32..64).map(|v| v as f32).collect();

    // The cosine query must use the cosine index. Before the fix the first
    // keyed index (idx_l2) was selected, vetoed on the metric mismatch, and
    // the whole column brute-forced even though idx_cos matched.
    let mut scan = dataset.scan();
    scan.nearest("vec", &key, 5).unwrap();
    scan.distance_metric(MetricType::Cosine);
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNSubIndex") && plan.to_lowercase().contains("cosine"),
        "Expected the cosine index to answer a cosine query, got plan:\n{}",
        plan
    );

    // An L2 query still selects the L2 index.
    let mut scan = dataset.scan();
    scan.nearest("vec", &key, 5).unwrap();
    scan.distance_metric(MetricType::L2);
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNSubIndex") && plan.to_lowercase().contains("l2"),
        "Expected the L2 index to answer an L2 query, got plan:\n{}",
        plan
    );
}

/// A query that names no metric ranks by the chosen index's metric even when its
/// fragment scope misses every segment of that index and the search runs flat KNN, so
/// `_distance` keeps one scale whichever fragments the scope selects.
#[rstest]
#[case::automatic_selection(false)]
#[case::explicit_segments(true)]
#[tokio::test]
async fn test_knn_no_metric_uses_index_metric_outside_index_coverage(
    #[case] has_explicit_segments: bool,
) {
    // F0 (ids 0..3) is indexed and F1 (ids 3..6) is appended afterwards. On F1 cosine
    // and L2 rank in reverse order: id 3 is nearest by angle and farthest by L2.
    let vectors: [[f32; 4]; 6] = [
        [3.0, 1.0, 0.0, 0.0],
        [1.0, 2.0, 0.0, 0.0],
        [4.0, 3.0, 0.0, 0.0],
        [10.0, 1.0, 0.0, 0.0],
        [0.6, 0.6, 0.0, 0.0],
        [2.0, 1.0, 0.0, 0.0],
    ];
    let rows_for = |ids: std::ops::Range<usize>| {
        gen_batch()
            .col("id", array::step_custom::<Int32Type>(ids.start as i32, 1))
            .col(
                "vec",
                array::cycle_vec(
                    array::cycle::<Float32Type>(vectors[ids].concat()),
                    Dimension::from(4),
                ),
            )
    };
    let mut dataset = rows_for(0..3)
        .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(3))
        .await
        .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(1, DistanceType::Cosine),
            true,
        )
        .await
        .unwrap();
    dataset
        .append(
            rows_for(3..6).into_reader_rows(RowCount::from(3), BatchCount::from(1)),
            None,
        )
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    assert_eq!(
        indices[0].fragment_bitmap.as_ref(),
        Some(&RoaringBitmap::from_iter([0]))
    );
    assert_eq!(dataset.fragments().len(), 2);

    let query = [1.0_f32, 0.0, 0.0, 0.0];
    let norm = |vector: &[f32]| {
        vector
            .iter()
            .map(|value| f64::from(*value).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let cosine_distance = |vector: &[f32; 4]| {
        let dot: f64 = vector
            .iter()
            .zip(query)
            .map(|(value, query_value)| f64::from(*value) * f64::from(query_value))
            .sum();
        1.0 - dot / (norm(vector) * norm(&query))
    };
    let mut scan = dataset.scan();
    scan.nearest("vec", &Float32Array::from(query.to_vec()), 3)
        .unwrap();
    scan.with_fragments(vec![dataset.fragments()[1].clone()]);
    if has_explicit_segments {
        scan.with_index_segments(vec![indices[0].uuid]).unwrap();
    }
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        !plan.contains("ANNSubIndex") && plan.contains("KNNVectorDistance: metric=cosine"),
        "{plan}"
    );
    let batch = scan.try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<Int32Type>().values();
    assert_eq!(ids, &[3, 5, 4], "{plan}");
    let distances = batch[DIST_COL].as_primitive::<Float32Type>().values();
    for (id, distance) in ids.iter().zip(distances.iter()) {
        let expected = cosine_distance(&vectors[*id as usize]);
        assert!(
            (f64::from(*distance) - expected).abs() <= 1e-6,
            "id={id}: distance={distance}, expected={expected}"
        );
    }
}

#[rstest]
#[case::zero_k(Arc::new(Float32Array::from(vec![0.0; 4])), 0, "k must be positive")]
#[case::empty_query(
    Arc::new(Float32Array::from(Vec::<f32>::new())),
    1,
    "Query vector must have non-zero length"
)]
#[case::primitive_dimension(
    Arc::new(Float32Array::from(vec![0.0; 3])),
    1,
    "query dim(3) doesn't match the column vec vector dim(4)"
)]
#[case::list_dimension(
    Arc::new(ListArray::from_iter_primitive::<Float32Type, _, _>([Some(vec![Some(0.0); 3])])),
    1,
    "query dim(3) doesn't match the column vec vector dim(4)"
)]
#[case::fixed_size_list_dimension(
    Arc::new(FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; 3]), 3).unwrap()),
    1,
    "query dim(3) doesn't match the column vec vector dim(4)"
)]
#[tokio::test]
async fn test_nearest_rejects_invalid_query(
    #[case] query: ArrayRef,
    #[case] k: usize,
    #[case] message: &str,
    #[values(false, true)] has_fragments: bool,
) {
    let fixture = FragmentVectorFixture::new(false, false).await;
    let mut scanner = fixture.dataset.scan();
    if has_fragments {
        scanner.with_fragments(fixture.dataset.fragments()[1..].to_vec());
    }
    let Err(err) = scanner.nearest("vec", query.as_ref(), k) else {
        panic!("expected invalid query to be rejected");
    };
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(err.to_string().contains(message), "unexpected error: {err}");
}

#[rstest]
#[case::whole_dataset(false)]
#[case::fragments_first(true)]
#[tokio::test]
async fn test_nearest_rejects_query_type_mismatch(#[case] has_fragments: bool) {
    let (_tmp_dir, dataset) = make_binary_vector_dataset().await.unwrap();
    let mut scanner = dataset.scan();
    if has_fragments {
        scanner.with_fragments(dataset.fragments().to_vec());
    }
    let query = Float32Array::from(vec![0.0; 4]);
    let Err(err) = scanner.nearest("bin", &query, 1) else {
        panic!("expected incompatible query type to be rejected");
    };
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(
        err.to_string()
            .contains("Column bin has element type UInt8 and the query vector is Float32"),
        "unexpected error: {err}"
    );
}

#[derive(Clone, Copy, Debug)]
enum RefinementIndex {
    Rq(u8),
    Sq,
    HnswSq,
}

impl RefinementIndex {
    fn params(self, metric: DistanceType) -> VectorIndexParams {
        let ivf = IvfBuildParams::new(2);
        match self {
            Self::Rq(bits) => VectorIndexParams::with_ivf_rq_params(
                metric,
                ivf,
                RQBuildParams::with_rotation_type(bits, RQRotationType::Fast),
            ),
            Self::Sq => {
                VectorIndexParams::with_ivf_sq_params(metric, ivf, SQBuildParams::default())
            }
            Self::HnswSq => VectorIndexParams::with_ivf_hnsw_sq_params(
                metric,
                ivf,
                HnswBuildParams::default().num_edges(4).ef_construction(16),
                SQBuildParams::default(),
            ),
        }
    }

    async fn build(self, dataset: &mut Dataset) {
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("idx".to_string()),
                &self.params(DistanceType::L2),
                true,
            )
            .await
            .unwrap();
    }
}

async fn refinement_cache_activity(dataset: &Dataset) -> CacheActivity {
    dataset
        .index_cache
        .diagnostics_by_type(CacheSnapshotMode::Refreshed)
        .await
        .by_type
        .unwrap()
        .activity
        .into_iter()
        .find(|entry| entry.type_name == "QuantizedRefinementResult")
        .map(|entry| entry.activity)
        .unwrap_or_default()
}

fn refinement_scan(dataset: &Dataset) -> Scanner {
    let query = Float32Array::from_iter_values((0..32).map(|value| value as f32));
    let mut scan = dataset.scan();
    scan.nearest("vec", &query, 10)
        .unwrap()
        .nprobes(2)
        .quantized_refine(40)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    scan
}

const CROSS_COLUMN_CACHE_K: usize = 4;
const CROSS_COLUMN_CACHE_REFINE_FACTOR: u32 = 2;
const CROSS_COLUMN_CACHE_QUANTIZED_REFINE: u32 = 4;

/// Cross-column refinement reranks the coarse candidates with its own key,
/// metric and final-space bounds, so one coarse entry serves every key.
async fn cross_column_refinement_scan(
    dataset: &Dataset,
    coarse: &FixedSizeListArray,
    refine: &dyn Array,
    batch: bool,
    bounds: (Option<f32>, Option<f32>),
) -> RecordBatch {
    let mut scan = dataset.scan();
    if batch {
        scan.nearest("coarse", coarse, CROSS_COLUMN_CACHE_K)
            .unwrap();
    } else {
        scan.nearest("coarse", coarse.value(0).as_ref(), CROSS_COLUMN_CACHE_K)
            .unwrap();
    }
    scan.distance_metric(MetricType::L2)
        .nprobes(2)
        .refine(CROSS_COLUMN_CACHE_REFINE_FACTOR)
        .quantized_refine(CROSS_COLUMN_CACHE_QUANTIZED_REFINE)
        .with_refine_column("full", refine, MetricType::L2)
        .unwrap()
        .distance_range(bounds.0, bounds.1)
        .with_row_id()
        .project(&[ROW_ID, DIST_COL])
        .unwrap();
    scan.try_into_batch().await.unwrap()
}

// Compare the actual rows and distance bits against the same snapshot with its
// result cache disabled. Counters alone cannot detect stale rankings.
async fn assert_refinement_cache(dataset: &Dataset, expect_hit: bool) -> RecordBatch {
    let before = refinement_cache_activity(dataset).await;
    let result = refinement_scan(dataset).try_into_batch().await.unwrap();
    let after = refinement_cache_activity(dataset).await;
    if expect_hit {
        assert!(after.hits > before.hits);
        assert_eq!(after.loads_started, before.loads_started);
    } else {
        assert_eq!(after.hits, before.hits);
        assert!(after.loads_succeeded > before.loads_succeeded);
    }
    let mut uncached = dataset.clone();
    uncached.index_cache = Arc::new(DSIndexCache(LanceCache::no_cache()));
    let reference = refinement_scan(&uncached).try_into_batch().await.unwrap();
    assert_eq!(result, reference);
    result
}

#[rstest]
#[case::branch(|ds: &mut Dataset| Arc::make_mut(&mut ds.manifest).branch = Some("other".to_string()))]
#[case::incarnation(|ds: &mut Dataset| Arc::make_mut(&mut ds.manifest).transaction_file = Some("new-transaction.txn".to_string()))]
#[case::version(|ds: &mut Dataset| Arc::make_mut(&mut ds.manifest).version += 1)]
#[case::manifest_generation(|ds: &mut Dataset| ds.table_state.manifest_location.e_tag = Some("new-etag".to_string()))]
#[case::manifest_path(|ds: &mut Dataset| ds.table_state.manifest_location.path = ds.table_state.manifest_location.path.clone().join("other"))]
#[tokio::test]
async fn test_quantized_refinement_cache_snapshot_identity(#[case] change: fn(&mut Dataset)) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    fixture.make_rq_vector_index(8).await.unwrap();
    let index = fixture
        .dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|idx| idx.name == "idx")
        .unwrap()
        .clone();
    let query = lance_index::vector::Query {
        column: "vec".to_string(),
        key: Arc::new(Float32Array::from(vec![0.0; 32])),
        k: 10,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 2,
        maximum_nprobes: Some(2),
        search_effort: 0.5,
        ef: None,
        refine_factor: None,
        metric_type: Some(DistanceType::L2),
        use_index: true,
        query_parallelism: 0,
        dist_q_c: 0.0,
        approx_mode: ApproxMode::Normal,
        rq_graph_scoring: Default::default(),
        segment_ef: Default::default(),
    };
    let options = QuantizedRefinementOptions {
        result_count: 10,
        exact_factor: None,
    };
    let first = QuantizedRefinementCache::for_segment(&fixture.dataset, &index, &query, options)
        .await
        .unwrap()
        .unwrap();
    let mut changed = fixture.dataset.clone();
    change(&mut changed);
    let second = QuantizedRefinementCache::for_segment(&changed, &index, &query, options)
        .await
        .unwrap()
        .unwrap();
    assert_ne!(first.identity, second.identity);
    let exact = QuantizedRefinementCache::for_segment(
        &fixture.dataset,
        &index,
        &query,
        QuantizedRefinementOptions {
            exact_factor: Some(1),
            ..options
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert_ne!(first.identity, exact.identity);
}

#[rstest]
#[case::rq4(RefinementIndex::Rq(4))]
#[case::rq8(RefinementIndex::Rq(8))]
#[case::sq8(RefinementIndex::Sq)]
#[case::hnsw_sq8(RefinementIndex::HnswSq)]
#[tokio::test]
async fn test_quantized_refinement_cache_queries(#[case] index: RefinementIndex) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    index.build(&mut fixture.dataset).await;
    let dataset = &fixture.dataset;
    let first = assert_refinement_cache(dataset, false).await;
    assert_eq!(assert_refinement_cache(dataset, true).await, first);

    let before = refinement_cache_activity(dataset).await;
    // Projection and exact refinement are outside the entry. An exact stage
    // changes the quantized result budget and must get its own entry.
    let mut projected = refinement_scan(dataset);
    projected.project(&["i"]).unwrap();
    let projected = projected.try_into_batch().await.unwrap();
    assert_eq!(batch_row_ids(&projected), batch_row_ids(&first));
    assert!(refinement_cache_activity(dataset).await.hits > before.hits);

    let mut exact = dataset.scan();
    let query = Float32Array::from_iter_values((0..32).map(|value| value as f32));
    exact
        .nearest("vec", &query, 10)
        .unwrap()
        .use_index(false)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    let exact = exact.try_into_batch().await.unwrap();
    let recall = batch_row_ids(&first)
        .iter()
        .filter(|id| batch_row_ids(&exact).contains(id))
        .count() as f64
        / 10.0;
    assert!(recall >= 0.5, "recall={recall}");

    for _ in 0..2 {
        let mut scan = refinement_scan(dataset);
        scan.refine(2);
        let result = scan.try_into_batch().await.unwrap();
        assert_eq!(result, exact);
    }

    let before = refinement_cache_activity(dataset).await;
    let mut changed_query = refinement_scan(dataset);
    changed_query
        .nearest("vec", &Float32Array::from(vec![1000.0; 32]), 10)
        .unwrap()
        .nprobes(2)
        .quantized_refine(40);
    let changed = changed_query.try_into_batch().await.unwrap();
    let mut changed_uncached = changed_query.clone();
    changed_uncached.with_fragments(dataset.fragments().to_vec());
    assert_eq!(changed, changed_uncached.try_into_batch().await.unwrap());
    assert_ne!(batch_row_ids(&changed), batch_row_ids(&first));
    assert_eq!(refinement_cache_activity(dataset).await.hits, before.hits);

    dataset.index_cache.clear().await;
    assert_eq!(assert_refinement_cache(dataset, false).await, first);
}

async fn check_hnsw_sq_candidates(
    dataset: &Dataset,
    query: &Float32Array,
    expect_realignment: bool,
) {
    let metadata = dataset.load_index_by_name("idx").await.unwrap().unwrap();
    // The index checks this mask against its own stored identifiers, so it is
    // built in the domain the segment stores -- what `build_prefilter` does
    // for the exec nodes.
    let prefilter = Arc::new(DatasetPreFilter::new_with_filter_future(
        Arc::new(dataset.clone()),
        std::slice::from_ref(&metadata),
        None,
        metadata.results_are_row_addrs(),
    ));
    let index = dataset
        .open_vector_index("vec", &metadata.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let hnsw = index.as_any().downcast_ref::<IvfHnswSqIndex>().unwrap();
    // This drives the index directly, below the exec that translates its hits,
    // so what it reports is whatever its own segment stores: row addresses
    // from `VECTOR_ROW_ADDR_DOMAIN_VERSION` onward, row ids before it.
    let mut live_scan = dataset.scan();
    let identity = if metadata.results_are_row_addrs() {
        live_scan.with_row_address();
        lance_core::ROW_ADDR
    } else {
        live_scan.with_row_id();
        ROW_ID
    };
    live_scan.project(&[identity]).unwrap();
    let live_batch = live_scan.try_into_batch().await.unwrap();
    let live: BTreeSet<_> = live_batch[identity]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .collect();

    const CANDIDATE_LIMIT: usize = 12;
    let mut shifted_offsets = false;
    for partition in 0..hnsw.total_partitions() {
        let loaded = hnsw
            .load_partition(partition, true, &NoOpMetricsCollector)
            .await
            .unwrap();
        if expect_realignment
            && let Some(positions) = hnsw
                .dropped_row_positions(partition, loaded.storage.len(), None)
                .await
                .unwrap()
        {
            shifted_offsets |= positions
                .iter()
                .enumerate()
                .any(|(old, new)| new.is_some_and(|new| new as usize != old));
        }
        if loaded.index.is_empty() {
            continue;
        }
        let key: ArrayRef = Arc::new(query.clone());
        let calc = loaded.storage.dist_calculator(key.clone(), 0.0);
        for ef in [CANDIDATE_LIMIT, 256] {
            let query = Query {
                column: "vec".into(),
                key: key.clone(),
                k: CANDIDATE_LIMIT,
                lower_bound: None,
                upper_bound: None,
                minimum_nprobes: 2,
                maximum_nprobes: Some(2),
                search_effort: 0.5,
                ef: Some(ef),
                segment_ef: Default::default(),
                refine_factor: None,
                metric_type: Some(DistanceType::L2),
                use_index: true,
                query_parallelism: 1,
                dist_q_c: 0.0,
                approx_mode: ApproxMode::default(),
                rq_graph_scoring: Default::default(),
            };
            let result = hnsw
                .search_in_partition_with_candidates(
                    partition,
                    &query,
                    prefilter.clone(),
                    &NoOpMetricsCollector,
                    CANDIDATE_LIMIT,
                )
                .await
                .unwrap();
            let row_ids = batch_row_ids(&result.batch);
            let distances = result.batch[DIST_COL].as_primitive::<Float32Type>();
            assert_eq!(result.candidates.len(), row_ids.len());
            assert!(!result.candidates.is_empty());
            assert!(result.candidates.len() <= CANDIDATE_LIMIT);
            let offsets: Vec<_> = result
                .candidates
                .iter()
                .zip(row_ids.iter())
                .zip(distances.values())
                .map(|((candidate, &row_id), &distance)| {
                    assert_eq!(candidate.partition_id as usize, partition);
                    assert_eq!(loaded.storage.row_id(candidate.offset_in_partition), row_id);
                    assert!(live.contains(&row_id));
                    assert!(distance.is_finite());
                    assert_eq!(calc.distance(candidate.offset_in_partition), distance);
                    candidate.offset_in_partition
                })
                .collect();
            dataset.index_cache.clear().await;
            let scored = hnsw
                .score_partition_candidates(partition, &query, &offsets, &NoOpMetricsCollector)
                .await
                .unwrap();
            assert_eq!(scored, result.batch);
        }
    }
    assert!(
        !expect_realignment || shifted_offsets,
        "a live node must have shifted"
    );
}

#[rstest]
#[case::row_addresses(false, false)]
#[case::stable_row_ids(true, false)]
#[case::deferred_row_addresses(false, true)]
#[tokio::test]
async fn test_quantized_refinement_cache_snapshot_lifecycle(
    #[values(RefinementIndex::Rq(8), RefinementIndex::Sq, RefinementIndex::HnswSq)]
    index: RefinementIndex,
    #[case] stable_row_ids: bool,
    #[case] defer_remap: bool,
) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, stable_row_ids)
        .await
        .unwrap();
    index.build(&mut fixture.dataset).await;
    let query = Float32Array::from_iter_values((0..32).map(|value| value as f32));
    if matches!(index, RefinementIndex::HnswSq) {
        Box::pin(check_hnsw_sq_candidates(&fixture.dataset, &query, false)).await;
    }
    let original_version = fixture.dataset.version().version;
    let original = assert_refinement_cache(&fixture.dataset, false).await;
    assert_refinement_cache(&fixture.dataset, true).await;

    fixture.dataset.delete("i = 0").await.unwrap();
    let deleted = assert_refinement_cache(&fixture.dataset, false).await;
    assert!(!batch_row_ids(&deleted).contains(&0));
    assert_refinement_cache(&fixture.dataset, true).await;

    for target_rows_per_fragment in [150, 500] {
        let version = fixture.dataset.version().version;
        Box::pin(compact_files(
            &mut fixture.dataset,
            CompactionOptions {
                target_rows_per_fragment,
                defer_index_remap: defer_remap,
                materialize_deletions_threshold: 0.0,
                ..Default::default()
            },
            None,
        ))
        .await
        .unwrap();
        assert!(
            fixture.dataset.version().version > version,
            "compaction must commit a new snapshot"
        );
        let result = assert_refinement_cache(&fixture.dataset, false).await;
        assert_refinement_cache(&fixture.dataset, true).await;
        if matches!(index, RefinementIndex::HnswSq) {
            let cold = Dataset::open(fixture.dataset.uri()).await.unwrap();
            let cold_result = assert_refinement_cache(&cold, false).await;
            Box::pin(check_hnsw_sq_candidates(
                &cold,
                &query,
                defer_remap && target_rows_per_fragment == 150,
            ))
            .await;
            let warm = Dataset::open(fixture.dataset.uri()).await.unwrap();
            warm.prewarm_index("idx").await.unwrap();
            let warm_result = assert_refinement_cache(&warm, false).await;
            Box::pin(check_hnsw_sq_candidates(&warm, &query, false)).await;
            assert_eq!(cold_result, warm_result);
            assert_eq!(result, cold_result);
        }
        let mut exact = fixture.dataset.scan();
        exact
            .nearest("vec", &query, 10)
            .unwrap()
            .use_index(false)
            .with_row_id()
            .project(&[ROW_ID])
            .unwrap();
        let expected = batch_row_ids(&exact.try_into_batch().await.unwrap());
        let recall = batch_row_ids(&result)
            .iter()
            .filter(|id| expected.contains(id))
            .count() as f64
            / 10.0;
        assert!(
            recall >= 0.5,
            "recall={recall}, index={index:?}, defer_remap={defer_remap}"
        );
    }

    fixture.append_new_data().await.unwrap();
    let before = refinement_cache_activity(&fixture.dataset).await;
    let appended = refinement_scan(&fixture.dataset)
        .try_into_batch()
        .await
        .unwrap();
    let mut uncached = fixture.dataset.clone();
    uncached.index_cache = Arc::new(DSIndexCache(LanceCache::no_cache()));
    assert_eq!(
        appended,
        refinement_scan(&uncached).try_into_batch().await.unwrap()
    );
    assert_eq!(
        refinement_cache_activity(&fixture.dataset)
            .await
            .loads_started,
        before.loads_started
    );
    fixture
        .dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_refinement_cache(&fixture.dataset, false).await;

    index.build(&mut fixture.dataset).await;
    assert_refinement_cache(&fixture.dataset, false).await;
    let old = fixture
        .dataset
        .checkout_version(original_version)
        .await
        .unwrap();
    assert_eq!(assert_refinement_cache(&old, true).await, original);
}

#[rstest]
#[case::filter(0)]
#[case::fragment_subset(1)]
#[case::external_mask(2)]
#[case::unproven_manifest(3)]
#[tokio::test]
async fn test_quantized_refinement_cache_bypass(
    #[values(RefinementIndex::Rq(8), RefinementIndex::Sq, RefinementIndex::HnswSq)]
    index: RefinementIndex,
    #[case] restriction: u8,
) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    index.build(&mut fixture.dataset).await;
    assert_refinement_cache(&fixture.dataset, false).await;
    if restriction == 3 {
        Arc::make_mut(&mut fixture.dataset.manifest).transaction_file = None;
        fixture.dataset.table_state.manifest_location.e_tag = None;
    }
    let dataset = &fixture.dataset;
    let before = refinement_cache_activity(dataset).await;
    for _ in 0..2 {
        let mut scan = refinement_scan(dataset);
        match restriction {
            0 => {
                scan.prefilter(true).filter("i >= 1").unwrap();
            }
            1 => {
                scan.with_fragments(vec![dataset.fragments()[0].clone()]);
            }
            2 => {
                scan.with_row_id_prefilter(RowAddrMask::default());
            }
            _ => {}
        }
        let result = scan.try_into_batch().await.unwrap();
        assert_eq!(result.num_rows(), 10);
    }
    let after = refinement_cache_activity(dataset).await;
    assert_eq!(after.hits, before.hits);
    assert_eq!(after.loads_started, before.loads_started);
}

// The cached entry is the coarse partition batch, so a different refinement
// key must legitimately reuse it and still rerank in its own final space.
#[rstest]
#[case::single(false)]
#[case::batch(true)]
#[tokio::test]
async fn test_quantized_refinement_cache_cross_column_refinement(#[case] batch: bool) {
    const COARSE_DIM: u32 = 8;
    const FULL_DIM: u32 = 16;

    let mut dataset = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col(
            "coarse",
            array::rand_vec::<Float32Type>(Dimension::from(COARSE_DIM)),
        )
        .col(
            "full",
            array::rand_vec::<Float32Type>(Dimension::from(FULL_DIM)),
        )
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(32))
        .await
        .unwrap();
    dataset
        .create_index(
            &["coarse"],
            IndexType::Vector,
            Some("rq".to_string()),
            &VectorIndexParams::with_ivf_rq_params(
                MetricType::L2,
                IvfBuildParams::new(2),
                RQBuildParams::with_rotation_type(8, RQRotationType::Fast),
            ),
            true,
        )
        .await
        .unwrap();

    let keys = |dim: u32, seed: f32| {
        let rows = if batch { 2 } else { 1 };
        let values = (0..rows * dim as usize)
            .map(|index| seed + index as f32 / 64.0)
            .collect::<Vec<_>>();
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), dim as i32).unwrap()
    };
    let coarse = keys(COARSE_DIM, 0.1);
    let first_keys = keys(FULL_DIM, 0.2);
    let second_keys = keys(FULL_DIM, 0.9);
    let refine = |keys: &FixedSizeListArray| -> ArrayRef {
        if batch {
            Arc::new(keys.clone())
        } else {
            keys.value(0)
        }
    };
    let first_refine = refine(&first_keys);
    let second_refine = refine(&second_keys);

    let mut uncached = dataset.clone();
    uncached.index_cache = Arc::new(DSIndexCache(LanceCache::no_cache()));
    let unbounded = cross_column_refinement_scan(
        &uncached,
        &coarse,
        first_refine.as_ref(),
        batch,
        (None, None),
    )
    .await;
    // Bound the refinement space around its median so the range rejects rows.
    // The filter sees every coarse candidate, so the bound must come from the
    // refined output rather than the candidate budget.
    let mut distances = unbounded[DIST_COL]
        .as_primitive::<Float32Type>()
        .values()
        .to_vec();
    distances.sort_by(f32::total_cmp);
    let bounds = (Some(distances[0]), Some(distances[distances.len() / 2]));
    let first_reference =
        cross_column_refinement_scan(&uncached, &coarse, first_refine.as_ref(), batch, bounds)
            .await;
    let second_reference =
        cross_column_refinement_scan(&uncached, &coarse, second_refine.as_ref(), batch, bounds)
            .await;
    assert!(first_reference.num_rows() < unbounded.num_rows());

    let before = refinement_cache_activity(&dataset).await;
    let first =
        cross_column_refinement_scan(&dataset, &coarse, first_refine.as_ref(), batch, bounds).await;
    let missed = refinement_cache_activity(&dataset).await;
    assert_eq!(missed.hits, before.hits);
    assert!(missed.loads_succeeded > before.loads_succeeded);

    let warm =
        cross_column_refinement_scan(&dataset, &coarse, first_refine.as_ref(), batch, bounds).await;
    let warmed = refinement_cache_activity(&dataset).await;
    assert!(warmed.hits > missed.hits);
    assert_eq!(warmed.loads_started, missed.loads_started);

    // A different refinement key reuses the coarse candidates but must not
    // reuse its predecessor's final distances.
    let second =
        cross_column_refinement_scan(&dataset, &coarse, second_refine.as_ref(), batch, bounds)
            .await;
    let reused = refinement_cache_activity(&dataset).await;
    assert!(reused.hits > warmed.hits);
    assert_eq!(reused.loads_started, missed.loads_started);

    assert_eq!(first, first_reference);
    assert_eq!(warm, first_reference);
    assert_eq!(second, second_reference);
    assert_ne!(
        first_reference[DIST_COL]
            .as_primitive::<Float32Type>()
            .values(),
        second_reference[DIST_COL]
            .as_primitive::<Float32Type>()
            .values()
    );
    for result in [&first, &second] {
        assert!(
            result[DIST_COL]
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .all(|distance| *distance >= bounds.0.unwrap() && *distance <= bounds.1.unwrap()),
            "final-space bounds must apply to cached coarse candidates"
        );
    }
}

#[rstest]
#[tokio::test]
async fn test_quantized_refinement_cache_shallow_clone_divergence(
    #[values(RefinementIndex::Rq(8), RefinementIndex::Sq, RefinementIndex::HnswSq)]
    index: RefinementIndex,
) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    index.build(&mut fixture.dataset).await;
    let original = assert_refinement_cache(&fixture.dataset, false).await;
    let clone_uri = TempStrDir::default();
    let mut cloned = fixture
        .dataset
        .shallow_clone(clone_uri.as_str(), fixture.dataset.version().version, None)
        .await
        .unwrap();
    assert_refinement_cache(&cloned, false).await;
    cloned.delete("i < 20").await.unwrap();
    let changed = assert_refinement_cache(&cloned, false).await;
    assert_ne!(batch_row_ids(&changed), batch_row_ids(&original));
    assert_eq!(
        assert_refinement_cache(&fixture.dataset, true).await,
        original
    );
}

#[rstest]
#[case::rq4(RefinementIndex::Rq(4))]
#[case::rq8(RefinementIndex::Rq(8))]
#[case::sq8(RefinementIndex::Sq)]
#[case::hnsw_sq8(RefinementIndex::HnswSq)]
#[tokio::test]
async fn test_quantized_refinement_cache_saves_scoring_without_vector_reads(
    #[case] index: RefinementIndex,
) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    index.build(&mut fixture.dataset).await;
    // Delete only this test's temporary data files. A fully indexed row-ID-only
    // query must work on both misses and hits without those original vectors.
    for fragment in fixture.dataset.fragments().iter() {
        for file in &fragment.files {
            fixture
                .dataset
                .table_state
                .storage
                .delete(&fixture.dataset.data_dir().join(file.path.as_str()))
                .await
                .unwrap();
        }
    }
    let stats = Arc::new(Mutex::new(ExecutionSummaryCounts::default()));
    let mut results = Vec::with_capacity(2);
    let mut comparisons = Vec::with_capacity(2);
    for _ in 0..2 {
        let mut scan = refinement_scan(&fixture.dataset);
        let captured = stats.clone();
        scan.scan_stats_callback(Arc::new(move |summary| {
            *captured.lock().unwrap() = summary.clone()
        }));
        results.push(scan.try_into_batch().await.unwrap());
        comparisons.push(stats.lock().unwrap().index_comparisons);
    }
    assert_eq!(results[0], results[1]);
    // Centroid ranking still executes on a hit; partition candidate discovery
    // and selected scoring must not be counted again.
    assert!(
        comparisons[0] > comparisons[1],
        "comparisons={comparisons:?}"
    );
    assert_eq!(stats.lock().unwrap().bytes_read, 0);
    let mut exact = refinement_scan(&fixture.dataset);
    exact.refine(2);
    let error = exact.try_into_batch().await.unwrap_err();
    assert!(
        matches!(
            error,
            Error::IO { .. } | Error::NotFound { .. } | Error::Execution { .. }
        ),
        "{error:?}"
    );
    assert!(
        error.to_string().to_lowercase().contains("not found")
            || error.to_string().contains("No such file"),
        "{error}"
    );

    // Flat fallback may read the newly appended vectors, while the old indexed
    // candidates still work with their original data files absent.
    fixture.append_new_data().await.unwrap();
    let appended = refinement_scan(&fixture.dataset)
        .try_into_batch()
        .await
        .unwrap();
    let mut uncached = fixture.dataset.clone();
    uncached.index_cache = Arc::new(DSIndexCache(LanceCache::no_cache()));
    assert_eq!(
        appended,
        refinement_scan(&uncached).try_into_batch().await.unwrap()
    );
    for file in &fixture.dataset.fragments().last().unwrap().files {
        fixture
            .dataset
            .table_state
            .storage
            .delete(&fixture.dataset.data_dir().join(file.path.as_str()))
            .await
            .unwrap();
    }
    let error = refinement_scan(&fixture.dataset)
        .try_into_batch()
        .await
        .unwrap_err();
    assert!(
        matches!(
            error,
            Error::IO { .. } | Error::NotFound { .. } | Error::Execution { .. }
        ),
        "{error:?}"
    );
    assert!(
        error.to_string().to_lowercase().contains("not found")
            || error.to_string().contains("No such file"),
        "{error}"
    );
}

#[rstest]
#[case::row_addresses(false, false)]
#[case::stable_row_ids(true, false)]
#[case::overlay(false, true)]
#[case::stable_overlay(true, true)]
#[tokio::test]
async fn test_quantized_refinement_cache_vector_update(
    #[values(RefinementIndex::Rq(8), RefinementIndex::Sq, RefinementIndex::HnswSq)]
    index: RefinementIndex,
    #[case] stable_row_ids: bool,
    #[case] is_overlay: bool,
) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, stable_row_ids)
        .await
        .unwrap();
    index.build(&mut fixture.dataset).await;
    let original = assert_refinement_cache(&fixture.dataset, false).await;
    if is_overlay {
        let field_id = fixture.dataset.schema().field("vec").unwrap().id;
        let fragment = fixture.dataset.get_fragment(0).unwrap();
        let mut writer = fragment
            .write_overlay(&fixture.dataset.schema().project_by_ids(&[field_id], true))
            .await
            .unwrap();
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![100000.0; 32]), 32)
                .unwrap();
        // The first fragment's row IDs equal its offsets under both fixture
        // schemes. Update an actual result, including when HNSW omitted row 0.
        let offset = batch_row_ids(&original)
            .into_iter()
            .find(|id| *id < 80)
            .unwrap();
        let update = RecordBatch::try_from_iter([
            (
                ROW_ADDR,
                Arc::new(UInt64Array::from(vec![u64::from(
                    RowAddress::new_from_parts(0, offset as u32),
                )])) as ArrayRef,
            ),
            ("vec", Arc::new(vectors) as ArrayRef),
        ])
        .unwrap();
        writer.write_batch(&update).await.unwrap();
        let group = writer.finish().await.unwrap().unwrap();
        fixture.dataset = Dataset::commit(
            WriteDestination::Dataset(Arc::new(fixture.dataset.clone())),
            Operation::DataOverlay {
                groups: vec![group],
            },
            Some(fixture.dataset.version().version),
            None,
            None,
            Default::default(),
            false,
        )
        .await
        .unwrap();
        assert!(!fixture.dataset.fragments()[0].overlays.is_empty());
    } else {
        let literal = format!("array[{}]", vec!["100000.0"; 32].join(","));
        let updated = UpdateBuilder::new(Arc::new(fixture.dataset.clone()))
            .update_where("i < 10")
            .unwrap()
            .set("vec", &literal)
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        fixture.dataset = updated.new_dataset.as_ref().clone();
    }
    let before = refinement_cache_activity(&fixture.dataset).await;
    let result = refinement_scan(&fixture.dataset)
        .try_into_batch()
        .await
        .unwrap();
    let mut uncached = fixture.dataset.clone();
    uncached.index_cache = Arc::new(DSIndexCache(LanceCache::no_cache()));
    assert_eq!(
        result,
        refinement_scan(&uncached).try_into_batch().await.unwrap()
    );
    assert_ne!(batch_row_ids(&result), batch_row_ids(&original));
    // Updated vector rows take the flat/overlay path, so no completed result
    // from the old indexed snapshot is eligible.
    assert_eq!(
        refinement_cache_activity(&fixture.dataset)
            .await
            .loads_started,
        before.loads_started
    );
    fixture
        .dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    if is_overlay {
        // Appending segments does not consume overlays of already indexed rows.
        // A replacement index incorporates their current vector values.
        index.build(&mut fixture.dataset).await;
    }
    assert_refinement_cache(&fixture.dataset, false).await;
    assert_refinement_cache(&fixture.dataset, true).await;
}

#[rstest]
#[case::rq4(4)]
#[case::rq8(8)]
#[tokio::test]
async fn test_ivf_rq_quantized_refinement(#[case] num_bits: u8) {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    test_ds.make_rq_vector_index(num_bits).await.unwrap();
    let query_vector = Float32Array::from_iter_values((0..32).map(|value| value as f32));

    let mut accurate = test_ds.dataset.scan();
    accurate
        .nearest("vec", &query_vector, 10)
        .unwrap()
        .nprobes(2)
        .approx_mode(ApproxMode::Accurate)
        .with_row_id()
        .project(&["i"])
        .unwrap();
    let accurate_results = accurate.try_into_batch().await.unwrap();

    // The fixture has 400 rows across multiple fragments. This factor makes
    // the Fast candidate pass exhaustive, so selected-candidate scoring
    // must produce the same top-k set as native Accurate RQ search. Ties in
    // approximate scores may appear in a different order.
    let mut quantized = test_ds.dataset.scan();
    quantized
        .nearest("vec", &query_vector, 10)
        .unwrap()
        .nprobes(2)
        .quantized_refine(40)
        .with_row_id()
        .project(&["i"])
        .unwrap();
    let plan = quantized.explain_plan(false).await.unwrap();
    assert!(plan.contains("quantized_refine_factor=40"), "{plan}");
    assert!(!plan.contains("KNNVectorDistance"), "{plan}");
    let quantized_results = quantized.try_into_batch().await.unwrap();
    let quantized_ids = BTreeSet::from_iter(batch_row_ids(&quantized_results));
    let accurate_ids = BTreeSet::from_iter(batch_row_ids(&accurate_results));
    assert_eq!(quantized_ids, accurate_ids);
    assert!(
        quantized_results[DIST_COL]
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .all(|distance| distance.is_finite())
    );

    // Exact refinement remains a separate final stage and still reads the
    // original vectors only when the caller explicitly asks for it.
    let mut exact = test_ds.dataset.scan();
    exact
        .nearest("vec", &query_vector, 10)
        .unwrap()
        .use_index(false)
        .with_row_id()
        .project(&["i"])
        .unwrap();
    let exact_results = exact.try_into_batch().await.unwrap();

    let mut quantized_then_exact = test_ds.dataset.scan();
    quantized_then_exact
        .nearest("vec", &query_vector, 10)
        .unwrap()
        .nprobes(2)
        .quantized_refine(40)
        .refine(2)
        .with_row_id()
        .project(&["i"])
        .unwrap();
    let plan = quantized_then_exact.explain_plan(false).await.unwrap();
    assert!(plan.contains("quantized_refine_factor=40"), "{plan}");
    assert!(plan.contains("KNNVectorDistance"), "{plan}");
    let quantized_then_exact_results = quantized_then_exact.try_into_batch().await.unwrap();
    assert_eq!(quantized_then_exact_results, exact_results);
}

#[rstest]
#[case::rq4(RefinementIndex::Rq(4))]
#[case::rq8(RefinementIndex::Rq(8))]
#[case::sq8(RefinementIndex::Sq)]
#[case::hnsw_sq8(RefinementIndex::HnswSq)]
#[tokio::test]
async fn test_quantized_refinement_merges_unindexed_distance_scales(
    #[case] index: RefinementIndex,
    #[values(DistanceType::Cosine, DistanceType::L2, DistanceType::Dot)] metric: DistanceType,
    #[values(false, true)] exact_refine: bool,
    #[values(None, Some((0.15, 0.25)), Some((0.28, 0.32)))] range: Option<(f32, f32)>,
) {
    const DIM: usize = 32;
    let make_batch = |rows: usize, first: f32, nearest_boost: f32| {
        let mut values = Vec::with_capacity(rows * DIM);
        for row in 0..rows {
            // Separate the nearest ten so recall measures the merge rather
            // than approximation noise among nearly tied RQ4 scores.
            let boost = if row < 10 { nearest_boost } else { 0.0 };
            let x = first + boost + row as f32 * 0.0001;
            let tail: Vec<f32> = (1..DIM)
                .map(|dim| ((row * 37 + dim * 19) as f32).sin())
                .collect();
            let norm = tail.iter().map(|value| value * value).sum::<f32>().sqrt();
            values.push(x);
            values.extend(tail.iter().map(|value| value / norm * (1.0 - x * x).sqrt()));
        }
        RecordBatch::try_from_iter([(
            "vec",
            Arc::new(
                FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
                    .unwrap(),
            ) as ArrayRef,
        )])
        .unwrap()
    };
    let mut indexed = make_batch(128, 0.8, 0.04);
    if matches!(index, RefinementIndex::Sq | RefinementIndex::HnswSq) {
        // Keep the query within SQ's training bounds. Clipping a query outside
        // those bounds changes its stored-distance range and its exact recall.
        let mut values = indexed["vec"]
            .as_fixed_size_list()
            .values()
            .as_primitive::<Float32Type>()
            .values()
            .to_vec();
        values[127 * DIM..].fill(0.0);
        values[127 * DIM] = 1.0;
        indexed = RecordBatch::try_from_iter([(
            "vec",
            Arc::new(
                FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
                    .unwrap(),
            ) as ArrayRef,
        )])
        .unwrap();
    }
    let centroids = indexed["vec"].as_fixed_size_list().slice(0, 4);
    let tmp = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(indexed.clone())], indexed.schema()),
        &tmp,
        Some(WriteParams {
            max_rows_per_file: 32,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let ivf = IvfBuildParams::try_with_centroids(4, Arc::new(centroids)).unwrap();
    let params = match index {
        RefinementIndex::Rq(num_bits) => {
            let mut rq_params = RQBuildParams::with_rotation_type(num_bits, RQRotationType::Fast);
            let mut rotation = RabitQuantizer::new::<Float32Type>(num_bits, DIM as i32)
                .metadata_ref()
                .clone();
            // Reuse a fixed rotation so recall assertions are deterministic.
            for (index, signs) in rotation
                .fast_rotation_signs
                .as_mut()
                .unwrap()
                .iter_mut()
                .enumerate()
            {
                *signs = (index * 37 + 19) as u8;
            }
            rq_params.rotation = Some(rotation);
            VectorIndexParams::with_ivf_rq_params(metric, ivf, rq_params)
        }
        RefinementIndex::Sq => {
            VectorIndexParams::with_ivf_sq_params(metric, ivf, SQBuildParams::default())
        }
        RefinementIndex::HnswSq => VectorIndexParams::with_ivf_hnsw_sq_params(
            metric,
            ivf,
            HnswBuildParams::default().num_edges(4).ef_construction(16),
            SQBuildParams::default(),
        ),
    };
    dataset
        .create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let appended = make_batch(16, 0.7, 0.0);
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 5);

    let mut query = vec![0.0; DIM];
    query[0] = 1.0;
    let query = Float32Array::from(query);
    // Fixture ranges are expressed as 1 - cos. L2 on unit vectors is twice
    // that.
    let metric_scale = if metric == DistanceType::L2 { 2.0 } else { 1.0 };
    let mut exact = dataset.scan();
    exact
        .nearest("vec", &query, 10)
        .unwrap()
        .distance_metric(metric)
        .use_index(false)
        .with_row_id()
        .project::<&str>(&[])
        .unwrap();
    if let Some((lower, upper)) = range {
        exact.distance_range(Some(lower * metric_scale), Some(upper * metric_scale));
    }
    let expected = exact.try_into_batch().await.unwrap();
    let expected_ids = BTreeSet::from_iter(batch_row_ids(&expected));

    let mut scanner = dataset.scan();
    scanner
        .nearest("vec", &query, 10)
        .unwrap()
        .distance_metric(metric)
        .nprobes(4)
        .quantized_refine(64)
        .with_row_id()
        .project::<&str>(&[])
        .unwrap();
    if exact_refine {
        scanner.refine(2);
    }
    if let Some((lower, upper)) = range {
        scanner.distance_range(Some(lower * metric_scale), Some(upper * metric_scale));
    }
    let plan = scanner.explain_plan(false).await.unwrap();
    if exact_refine {
        // Score indexed candidates and unindexed rows once each before merging.
        assert_eq!(plan.matches("KNNVectorDistance").count(), 2, "{plan}");
    } else {
        // Only the unindexed scan computes vector distances. Indexed rows
        // retain their quantized scores without taking their original vectors.
        assert_eq!(plan.matches("KNNVectorDistance").count(), 1, "{plan}");
        assert!(!plan.contains("Take:"), "{plan}");
    }
    let results = scanner.try_into_batch().await.unwrap();
    assert_eq!(results.num_rows(), 10);
    let ids = batch_row_ids(&results);
    let recall = ids.iter().filter(|id| expected_ids.contains(id)).count();
    assert!(
        recall >= 5,
        "recall={recall}/10, metric={metric:?}, ids={ids:?}"
    );
    for (row, distance) in results[DIST_COL]
        .as_primitive::<Float32Type>()
        .values()
        .iter()
        .enumerate()
    {
        if let Some((lower, upper)) = range {
            assert!((lower * metric_scale..upper * metric_scale).contains(distance));
        }
        if RowAddress::from(ids[row]).fragment_id() == 4 {
            let offset = RowAddress::from(ids[row]).row_offset();
            let expected_distance = (1.0 - (0.7 + offset as f32 * 0.0001)) * metric_scale;
            assert!((distance - expected_distance).abs() < 1e-5);
        } else {
            assert!(
                range != Some((0.28, 0.32)),
                "indexed row passed appended-only bounds"
            );
        }
    }
}

#[tokio::test]
async fn test_quantized_refinement_scores_selective_prefilter_shortcut_rows() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    test_ds.make_rq_vector_index(4).await.unwrap();
    let query_vector = Float32Array::from_iter_values((0..32).map(|value| value as f32));

    let mut scanner = test_ds.dataset.scan();
    scanner
        .nearest("vec", &query_vector, 10)
        .unwrap()
        .minimum_nprobes(1)
        .maximum_nprobes(2)
        .prefilter(true)
        .filter("i = 0 OR i = 399")
        .unwrap()
        .quantized_refine(2)
        .distance_range(None, Some(f32::MAX));
    let results = scanner.try_into_batch().await.unwrap();

    assert_eq!(results.num_rows(), 2);
    assert!(
        results[DIST_COL]
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .all(|distance| distance.is_finite())
    );
}

/// When the index covers none of the searched fragments, quantized refinement
/// uses flat search like it does for the unindexed part of a mixed search.
#[rstest]
#[tokio::test]
async fn test_quantized_refinement_searches_only_unindexed_fragments(
    #[values(RefinementIndex::Rq(4), RefinementIndex::Sq, RefinementIndex::HnswSq)]
    index: RefinementIndex,
    #[values(false, true)] delete_indexed_rows: bool,
    #[values(None, Some(2))] refine_factor: Option<u32>,
) {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    index.build(&mut test_ds.dataset).await;
    let indexed_fragments = test_ds.dataset.fragments().len();
    test_ds.append_new_data().await.unwrap();
    let appended = test_ds.dataset.fragments()[indexed_fragments..].to_vec();
    if delete_indexed_rows {
        test_ds.dataset.delete("i < 400").await.unwrap();
        assert_eq!(test_ds.dataset.fragments().as_slice(), appended);
    }

    let query = Float32Array::from_iter_values((0..32).map(|value| value as f32));
    let search = async |use_index: bool| {
        let mut scan = test_ds.dataset.scan();
        scan.nearest("vec", &query, 5)
            .unwrap()
            .use_index(use_index)
            .with_row_id()
            .project(&["i"])
            .unwrap();
        if use_index {
            scan.quantized_refine(4);
        }
        if let Some(factor) = refine_factor {
            scan.refine(factor);
        }
        if !delete_indexed_rows {
            scan.with_fragments(appended.clone());
        }
        scan.try_into_batch().await.unwrap()
    };
    let expected = search(false).await;
    assert_eq!(expected.num_rows(), 5);
    assert_eq!(search(true).await, expected);
}

#[tokio::test]
async fn sq_hnsw_quantized_refinement_reuses_distances() {
    let path = TempStrDir::default();
    let mut dataset = gen_batch()
        .col("vec", array::rand_vec::<Float32Type>(Dimension::from(8)))
        .into_dataset_with_params(
            path.as_str(),
            FragmentCount::from(2),
            FragmentRowCount::from(64),
            Some(WriteParams {
                max_rows_per_file: 64,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    assert_eq!(dataset.fragments().len(), 2);
    RefinementIndex::HnswSq.build(&mut dataset).await;
    let dataset = DatasetBuilder::from_uri(path.as_str())
        .with_index_cache_size_bytes(0)
        .load()
        .await
        .unwrap();
    let query = Float32Array::from(vec![0.3; 8]);
    let scan = |k| {
        let mut scan = dataset.scan();
        scan.nearest("vec", &query, k)
            .unwrap()
            .nprobes(2)
            .ef(64)
            .with_row_id()
            .project(&[ROW_ID])
            .unwrap();
        scan
    };
    let run_with_stats = |mut scan: Scanner| async move {
        let stats = Arc::new(Mutex::new(ExecutionSummaryCounts::default()));
        let captured = stats.clone();
        scan.scan_stats_callback(Arc::new(move |summary| {
            *captured.lock().unwrap() = summary.clone();
        }));
        let batch = scan.try_into_batch().await.unwrap();
        let stats = stats.lock().unwrap().clone();
        (batch, stats)
    };
    let scored_rows = |batch: &RecordBatch| {
        batch_row_ids(batch)
            .into_iter()
            .zip(
                batch[DIST_COL]
                    .as_primitive::<Float32Type>()
                    .values()
                    .iter()
                    .map(|distance| distance.to_bits()),
            )
            .collect::<Vec<_>>()
    };
    let (native, native_stats) = run_with_stats(scan(32)).await;
    let mut refined = scan(8);
    refined.quantized_refine(4);
    let (refined, refined_stats) = run_with_stats(refined).await;
    assert_eq!(refined.num_rows(), 8);
    let native_distances = native[DIST_COL].as_primitive::<Float32Type>().values();
    assert!(
        native_distances[..9]
            .windows(2)
            .all(|pair| pair[0] < pair[1])
    );
    let native_rows = scored_rows(&native);
    assert_eq!(scored_rows(&refined), native_rows[..8]);

    let mut exact = scan(8);
    exact.use_index(false);
    let exact_ids = batch_row_ids(&exact.try_into_batch().await.unwrap());
    let matches = batch_row_ids(&refined)
        .iter()
        .filter(|id| exact_ids.contains(id))
        .count();
    assert!(matches >= 4, "recall@8 = {matches}/8");
    let loads = (native_stats.parts_loaded, refined_stats.parts_loaded);
    let comparisons = (
        native_stats.index_comparisons,
        refined_stats.index_comparisons,
    );
    assert_eq!(
        loads,
        (2, 2),
        "native and refined comparisons: {comparisons:?}"
    );
    assert_eq!(comparisons.0, comparisons.1);

    let lower = Some(native_distances[2]);
    let upper = Some(native_distances[7]);
    let mut native_bounded = scan(32);
    native_bounded.distance_range(lower, upper);
    let native_bounded = native_bounded.try_into_batch().await.unwrap();
    assert_eq!(scored_rows(&native_bounded), native_rows[2..7]);

    let mut refined_bounded = scan(8);
    refined_bounded
        .quantized_refine(4)
        .distance_range(lower, upper);
    let refined_bounded = refined_bounded.try_into_batch().await.unwrap();
    assert_eq!(scored_rows(&refined_bounded), scored_rows(&native_bounded));
}

#[rstest]
#[tokio::test]
async fn test_sq_quantized_refinement(
    #[values(RefinementIndex::Sq, RefinementIndex::HnswSq)] index: RefinementIndex,
    #[values(DistanceType::L2, DistanceType::Cosine, DistanceType::Dot)] metric: DistanceType,
    #[values(1, 3)] factor: u32,
    #[values(false, true)] exact_refine: bool,
    #[values(false, true)] filtered: bool,
) {
    let mut dataset = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("vec", array::rand_vec::<Float32Type>(Dimension::from(8)))
        .into_dataset_with_params(
            "memory://",
            FragmentCount::from(2),
            FragmentRowCount::from(32),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 32,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &index.params(metric),
            true,
        )
        .await
        .unwrap();
    let query = Float32Array::from(vec![0.3; 8]);
    let mut scan = dataset.scan();
    scan.nearest("vec", &query, 5)
        .unwrap()
        .distance_metric(metric)
        .nprobes(2)
        .ef(64)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    let stats = Arc::new(Mutex::new(ExecutionSummaryCounts::default()));
    let captured = stats.clone();
    scan.scan_stats_callback(Arc::new(move |summary| {
        *captured.lock().unwrap() = summary.clone();
    }));
    if filtered {
        scan.filter("id % 3 = 0").unwrap().prefilter(true);
    }
    let mut ground_truth = scan.clone();
    ground_truth.use_index(false);
    let ground_truth = ground_truth.try_into_batch().await.unwrap();
    let native = scan.try_into_batch().await.unwrap();
    let native_comparisons = stats.lock().unwrap().index_comparisons;
    scan.quantized_refine(factor);
    if exact_refine {
        scan.refine(2);
    }
    let result = scan.try_into_batch().await.unwrap();
    if matches!(index, RefinementIndex::Sq) && !exact_refine {
        assert_eq!(stats.lock().unwrap().index_comparisons, native_comparisons);
    }
    let expected = if exact_refine { &ground_truth } else { &native };
    assert_eq!(batch_row_ids(&result), batch_row_ids(expected));
    assert_eq!(result[DIST_COL].as_ref(), expected[DIST_COL].as_ref());
    let exact_ids = batch_row_ids(&ground_truth);
    let recall = batch_row_ids(&result)
        .iter()
        .filter(|id| exact_ids.contains(id))
        .count() as f64
        / 5.0;
    assert!(
        recall >= 0.5,
        "recall={recall}, index={index:?}, metric={metric:?}"
    );

    // Bounds must be honored on the stored SQ scale before top-k truncation.
    let lower = native[DIST_COL].as_primitive::<Float32Type>().value(1);
    scan.distance_range(Some(lower), None);
    let bounded = scan.try_into_batch().await.unwrap();
    assert!(
        bounded[DIST_COL]
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .all(|distance| *distance >= lower)
    );
    if !exact_refine {
        assert!(!batch_row_ids(&bounded).contains(&batch_row_ids(&native)[0]));
    }
}

#[rstest]
#[tokio::test]
async fn test_sq_quantized_refinement_rejects_unsupported_precision(
    #[values(RefinementIndex::Sq, RefinementIndex::HnswSq)] index: RefinementIndex,
) {
    let mut dataset = gen_batch()
        .col("vec", array::rand_vec::<Float32Type>(Dimension::from(8)))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(8))
        .await
        .unwrap();
    let mut params = index.params(DistanceType::L2);
    for stage in &mut params.stages {
        if let StageParams::SQ(sq) = stage {
            sq.num_bits = 4;
        }
    }
    dataset
        .create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let mut scan = dataset.scan();
    scan.nearest("vec", &Float32Array::from(vec![0.3; 8]), 5)
        .unwrap()
        .quantized_refine(2);
    let error = scan.try_into_batch().await.unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("requires SQ8, got SQ num_bits=4"),
        "{error}"
    );
}

#[rstest]
#[case::ordinary(false)]
#[case::quantized(true)]
#[tokio::test]
async fn test_sq_explicit_remap_persists_compact_storage(#[case] quantized: bool) {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    RefinementIndex::HnswSq.build(&mut fixture.dataset).await;
    let original = fixture
        .dataset
        .load_index_by_name("idx")
        .await
        .unwrap()
        .unwrap();
    fixture.dataset.delete("i = 0").await.unwrap();
    Box::pin(compact_files(
        &mut fixture.dataset,
        CompactionOptions {
            target_rows_per_fragment: 150,
            materialize_deletions_threshold: 0.0,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    ))
    .await
    .unwrap();
    remap_column_index(&mut fixture.dataset, &["vec"], Some("idx".into()))
        .await
        .unwrap();

    let fresh = Dataset::open(fixture.dataset.uri()).await.unwrap();
    let replacement = fresh.load_index_by_name("idx").await.unwrap().unwrap();
    assert_ne!(original.uuid, replacement.uuid);
    // Open the replacement files directly, with no FRI or partition cache.
    let raw = IvfHnswSqIndex::try_new(
        fresh.storage(None).await.unwrap(),
        fresh.indices_dir(),
        replacement.uuid,
        None,
        &LanceCache::no_cache(),
        LanceCache::no_cache(),
        HashMap::new(),
        Default::default(),
    )
    .await
    .unwrap();
    let mut persisted = Vec::new();
    let mut partition_sizes = Vec::new();
    for partition in 0..raw.total_partitions() {
        let storage = raw.load_partition_storage(partition, None).await.unwrap();
        persisted.extend(storage.row_ids().copied());
        partition_sizes.push(storage.len());
    }
    let tombstones = persisted
        .iter()
        .filter(|&&id| id == RowAddress::TOMBSTONE_ROW)
        .count();
    assert_eq!(
        tombstones,
        0,
        "tombstones across {} physical rows in replacement index",
        persisted.len()
    );
    assert_eq!(persisted.len(), 399, "physical rows in replacement index");
    let mut live_scan = fresh.scan();
    live_scan.with_row_id().project(&[ROW_ID]).unwrap();
    let mut live = batch_row_ids(&live_scan.try_into_batch().await.unwrap());
    live.sort_unstable();
    persisted.sort_unstable();
    assert_eq!(persisted, live);
    for (partition, size) in partition_sizes.into_iter().enumerate() {
        let loaded = raw
            .load_partition(partition, false, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            loaded.index.len(),
            size,
            "graph coverage in partition {partition}"
        );
    }

    let query = Float32Array::from_iter_values((0..32).map(|value| value as f32));
    let mut scan = fresh.scan();
    scan.nearest("vec", &query, 10)
        .unwrap()
        .nprobes(2)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    let mut exact = scan.clone();
    exact.use_index(false);
    if quantized {
        scan.quantized_refine(4);
    }
    let expected = batch_row_ids(&exact.try_into_batch().await.unwrap());
    let result = scan.try_into_batch().await.unwrap();
    let actual = batch_row_ids(&result);
    assert_eq!(actual.len(), 10);
    assert!(actual.iter().all(|id| live.binary_search(id).is_ok()));
    assert!(actual.iter().filter(|id| expected.contains(id)).count() >= 5);
    assert!(
        result[DIST_COL]
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .all(|d| d.is_finite())
    );
    if quantized {
        let cached = assert_refinement_cache(&fresh, false).await;
        assert_eq!(assert_refinement_cache(&fresh, true).await, cached);
        fresh
            .storage(None)
            .await
            .unwrap()
            .delete(
                &fresh
                    .indices_dir()
                    .join(replacement.uuid.to_string())
                    .join(INDEX_AUXILIARY_FILE_NAME),
            )
            .await
            .unwrap();
        let reopened = Dataset::open(fresh.uri()).await.unwrap();
        let error = refinement_scan(&reopened)
            .try_into_batch()
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains(INDEX_AUXILIARY_FILE_NAME),
            "{error}"
        );
    }
}

#[tokio::test]
async fn test_sq_quantized_refinement_validates_ef() {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    RefinementIndex::HnswSq.build(&mut fixture.dataset).await;
    let mut scan = refinement_scan(&fixture.dataset);
    scan.ef(399); // k=10, factor=40 requires 400 candidates.
    let error = scan.try_into_batch().await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("ef=399, candidate_count=400"),
        "{error}"
    );
    scan.ef(400).refine(2);
    let error = scan.try_into_batch().await.unwrap_err();
    assert!(
        error.to_string().contains("ef=400, candidate_count=800"),
        "{error}"
    );
    let query = Float32Array::from(vec![0.0; 32]);
    scan.nearest("vec", &query, usize::MAX)
        .unwrap()
        .quantized_refine(2);
    let error = scan.try_into_batch().await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("candidate count overflows"),
        "{error}"
    );
}

#[tokio::test]
async fn test_quantized_refinement_rejects_unsupported_index() {
    let mut test_ds = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    test_ds.make_vector_index().await.unwrap();
    let query_vector = Float32Array::from(vec![0.0; 32]);
    let mut scanner = test_ds.dataset.scan();
    scanner
        .nearest("vec", &query_vector, 5)
        .unwrap()
        .quantized_refine(2);
    let error = scanner.try_into_batch().await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("requires an IVF_RQ flat, IVF_SQ, or IVF_HNSW_SQ index")
    );
}

#[tokio::test]
async fn test_quantized_refinement_applies_range_before_candidate_truncation() {
    const DIM: usize = 32;
    const ROWS: usize = 64;
    let mut state = 0x1234_5678_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / (u32::MAX >> 8) as f32) * 2.0 - 1.0
    };
    let mut values = Vec::with_capacity(ROWS * DIM);
    for _ in 0..ROWS {
        let start = values.len();
        values.extend((0..DIM).map(|_| next()));
        let norm = values[start..]
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        values[start..].iter_mut().for_each(|value| *value /= norm);
    }
    let vectors =
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32).unwrap();
    let batch = RecordBatch::try_from_iter([("vec", Arc::new(vectors) as ArrayRef)]).unwrap();
    let tmp = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &tmp,
        None,
    )
    .await
    .unwrap();
    let mut rq_params = RQBuildParams::with_rotation_type(4, RQRotationType::Fast);
    let mut rotation = RabitQuantizer::new::<Float32Type>(4, DIM as i32)
        .metadata_ref()
        .clone();
    for (index, signs) in rotation
        .fast_rotation_signs
        .as_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *signs = (index * 37 + 19) as u8;
    }
    rq_params.rotation = Some(rotation);
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::with_ivf_rq_params(
                DistanceType::L2,
                IvfBuildParams::new(1),
                rq_params,
            ),
            true,
        )
        .await
        .unwrap();

    let mut query_state = 0x9e37_79b9_u32;
    let mut query = Vec::with_capacity(DIM);
    for _ in 0..DIM {
        query_state = query_state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        query.push(((query_state >> 8) as f32 / (u32::MAX >> 8) as f32) * 2.0 - 1.0);
    }
    let norm = query.iter().map(|value| value * value).sum::<f32>().sqrt();
    query.iter_mut().for_each(|value| *value /= norm);
    let query = Float32Array::from(query);

    let mut fast = dataset.scan();
    fast.nearest("vec", &query, 2)
        .unwrap()
        .nprobes(1)
        .approx_mode(ApproxMode::Fast)
        .fast_search()
        .with_row_id()
        .project::<&str>(&[])
        .unwrap();
    let fast = fast.try_into_batch().await.unwrap();
    let fast_ids = batch_row_ids(&fast);

    let mut accurate = dataset.scan();
    accurate
        .nearest("vec", &query, 2)
        .unwrap()
        .nprobes(1)
        .approx_mode(ApproxMode::Accurate)
        .fast_search()
        .with_row_id()
        .project::<&str>(&[])
        .unwrap();
    let accurate = accurate.try_into_batch().await.unwrap();
    let accurate_ids = batch_row_ids(&accurate);
    let accurate_distances = accurate[DIST_COL]
        .as_primitive::<Float32Type>()
        .values()
        .iter()
        .copied()
        .collect::<Vec<_>>();

    assert_eq!(fast_ids, vec![accurate_ids[1], accurate_ids[0]]);
    assert!(accurate_distances[0] < accurate_distances[1]);

    // The Fast winner is the farther Accurate candidate. With factor=1, a
    // post-truncation upper bound would discard it without ever scoring the
    // in-range candidate that the Fast pass ranked second.
    let upper_bound = (accurate_distances[0] + accurate_distances[1]) / 2.0;
    let mut accurate_range = dataset.scan();
    accurate_range
        .nearest("vec", &query, 1)
        .unwrap()
        .nprobes(1)
        .approx_mode(ApproxMode::Accurate)
        .distance_range(None, Some(upper_bound))
        .fast_search()
        .with_row_id()
        .project::<&str>(&[])
        .unwrap();
    let accurate_range = accurate_range.try_into_batch().await.unwrap();

    let mut quantized = dataset.scan();
    quantized
        .nearest("vec", &query, 1)
        .unwrap()
        .nprobes(1)
        .quantized_refine(1)
        .distance_range(None, Some(upper_bound))
        .fast_search()
        .with_row_id()
        .project::<&str>(&[])
        .unwrap();
    let quantized = quantized.try_into_batch().await.unwrap();

    assert_eq!(batch_row_ids(&quantized), batch_row_ids(&accurate_range));
    assert_eq!(quantized.num_rows(), 1);
    assert!(quantized[DIST_COL].as_primitive::<Float32Type>().value(0) < upper_bound);
}

/// A query whose probed partitions hold at least two scoring tasks' worth of
/// bytes (`SCORING_TASK_BYTES`) is scored by concurrent CPU tasks that merge
/// their heaps, unless the query asks for a single worker (#6475) or the
/// compute pool has only one worker; either way the result must be the exact
/// top-k, here checked against a flat scan over the same rows.
#[rstest]
#[case::automatic(0)]
#[case::single_worker(1)]
#[tokio::test]
async fn test_knn_scores_large_chunk_on_concurrent_tasks(#[case] query_parallelism: i32) {
    use crate::index::vector::ivf::v2::{PARALLEL_SCORING_CHUNKS, SCORING_TASK_BYTES};
    use rand::{Rng, SeedableRng};
    use std::sync::atomic::Ordering;

    // An automatic query follows the pool size; an explicit count of one pins
    // the chunk to a single task whatever the pool offers.
    let splits = query_parallelism != 1 && get_num_compute_intensive_cpus() >= 2;

    // The split counter is process-wide, so the cases must not interleave.
    static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _serial = SERIAL.lock().await;

    const DIM: usize = 1024;
    // Two exact (flat) partitions holding three tasks' worth of vectors in
    // all, so the split happens however unevenly k-means divides them.
    let rows = 3 * SCORING_TASK_BYTES.div_ceil(DIM * 4);
    let mut rng = rand::rngs::StdRng::seed_from_u64(1024);
    let vectors = Float32Array::from_iter_values((0..rows * DIM).map(|_| rng.random::<f32>()));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                DIM as i32,
            ),
            false,
        ),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..rows as i32)),
            Arc::new(FixedSizeListArray::try_new_from_values(vectors, DIM as i32).unwrap()),
        ],
    )
    .unwrap();
    let test_dir = TempStrDir::default();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(reader, &test_dir, None).await.unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(2, MetricType::L2),
            true,
        )
        .await
        .unwrap();

    let query = Float32Array::from_iter_values((0..DIM).map(|_| rng.random::<f32>()));
    let k = 5;
    let results = |use_index: bool| {
        let dataset = dataset.clone();
        let query = query.clone();
        async move {
            let mut scan = dataset.scan();
            scan.nearest("vec", &query, k).unwrap();
            scan.minimum_nprobes(2).maximum_nprobes(2);
            scan.use_index(use_index);
            scan.query_parallelism(query_parallelism);
            scan.project(&["id"]).unwrap();
            let batch = scan.try_into_batch().await.unwrap();
            let ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
            let dists = batch[DIST_COL]
                .as_primitive::<Float32Type>()
                .values()
                .to_vec();
            (ids, dists)
        }
    };
    let before = PARALLEL_SCORING_CHUNKS.load(Ordering::Relaxed);
    let indexed = results(true).await;
    assert_eq!(
        PARALLEL_SCORING_CHUNKS.load(Ordering::Relaxed) > before,
        splits,
        "query_parallelism={query_parallelism} should {}split the chunk",
        if splits { "" } else { "not " }
    );
    let flat = results(false).await;
    assert_eq!(indexed.0, flat.0);
    assert_eq!(indexed.0.len(), k);
    // The exact index and the flat scan take different L2 kernels, which
    // round differently in the last bits.
    for (indexed, flat) in indexed.1.iter().zip(&flat.1) {
        assert!((indexed - flat).abs() <= 1e-4 * flat, "{indexed} vs {flat}");
    }
}

/// A multivector query must score each row the same whatever the execution
/// batch size. Each query vector's top-k sort emits its output in batches of
/// that size, and one row id can appear in several of them because the index
/// stores one entry per sub-vector.
#[tokio::test]
async fn test_multivector_scores_do_not_depend_on_batch_size() {
    const DIM: i32 = 8;
    const SUB_VECTORS: usize = 8;
    const ROWS: usize = 200;
    let values = (0..ROWS * SUB_VECTORS * DIM as usize)
        .map(|i| ((i * 7919) % 1009) as f32 / 1009.0)
        .collect::<Vec<_>>();
    let sub_vectors =
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM).unwrap();
    let item = ArrowField::new("item", sub_vectors.data_type().clone(), true);
    let offsets = OffsetBuffer::from_lengths(vec![SUB_VECTORS; ROWS]);
    let vectors = ListArray::new(Arc::new(item), offsets, Arc::new(sub_vectors), None);
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "vec",
        vectors.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors.clone())]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(2, MetricType::Cosine),
            true,
        )
        .await
        .unwrap();

    let query = vectors.value(0);
    let search = |batch_size: Option<usize>| {
        let dataset = &dataset;
        let query = &query;
        async move {
            let mut scan = dataset.scan();
            scan.nearest("vec", query.as_ref(), 10)
                .unwrap()
                .minimum_nprobes(2)
                .with_row_id()
                .project::<&str>(&[])
                .unwrap();
            if let Some(batch_size) = batch_size {
                scan.batch_size(batch_size);
            }
            let batch = scan.try_into_batch().await.unwrap();
            batch_row_ids(&batch)
                .into_iter()
                .zip(
                    batch[DIST_COL]
                        .as_primitive::<Float32Type>()
                        .values()
                        .to_vec(),
                )
                .collect::<Vec<_>>()
        }
    };

    let expected = search(None).await;
    assert_eq!(expected.len(), 10);
    assert_eq!(search(Some(8)).await, expected);
}

fn batch_ids_and_dist_bits(batch: &RecordBatch) -> Vec<(u64, u32)> {
    batch_row_ids(batch)
        .into_iter()
        .zip(
            batch[DIST_COL]
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .map(|d| d.to_bits()),
        )
        .collect()
}

#[tokio::test]
async fn test_fused_ivf_rq_quantized_refine_bit_exact_parity_and_concurrency() {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    RefinementIndex::Rq(5).build(&mut fixture.dataset).await;
    let dataset = fixture.dataset;

    let query_vec = Float32Array::from(vec![0.37_f32; 32]);
    let k = 8usize;
    let factor = 4u32;

    // Reference via un-fused two-call VectorIndex methods.
    let index_meta = dataset.load_indices_by_name("idx").await.unwrap();
    assert_eq!(index_meta.len(), 1);
    let raw_index = dataset
        .open_vector_index("vec", &index_meta[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let query_array: ArrayRef = Arc::new(query_vec.clone());
    let (part_ids, q_c_dists) = raw_index
        .find_partitions(&Query {
            column: "vec".to_string(),
            key: query_array.clone(),
            k,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 4,
            maximum_nprobes: Some(4),
            search_effort: 1.0,
            ef: None,
            refine_factor: None,
            metric_type: Some(MetricType::L2),
            use_index: true,
            query_parallelism: 0,
            dist_q_c: 0.0,
            approx_mode: ApproxMode::Normal,
            rq_graph_scoring: Default::default(),
            segment_ef: Default::default(),
        })
        .unwrap();
    let mut ref_rows = Vec::new();
    for idx in 0..part_ids.len() {
        let part_id = part_ids.value(idx) as usize;
        let dist_q_c = q_c_dists.value(idx);
        let coarse_q = Query {
            column: "vec".to_string(),
            key: query_array.clone(),
            k,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 4,
            maximum_nprobes: Some(4),
            search_effort: 1.0,
            ef: None,
            refine_factor: None,
            metric_type: Some(MetricType::L2),
            use_index: true,
            query_parallelism: 0,
            dist_q_c,
            approx_mode: ApproxMode::Fast,
            rq_graph_scoring: Default::default(),
            segment_ef: Default::default(),
        };
        let discovered = raw_index
            .search_in_partition_with_candidates(
                part_id,
                &coarse_q,
                Arc::new(lance_index::prefilter::NoFilter),
                &NoOpMetricsCollector,
                k * factor as usize,
            )
            .await
            .unwrap();
        let offsets: Vec<u32> = discovered
            .candidates
            .iter()
            .map(|c| c.offset_in_partition)
            .collect();
        let mut score_q = coarse_q.clone();
        score_q.approx_mode = ApproxMode::Normal;
        let scored = raw_index
            .score_partition_candidates(part_id, &score_q, &offsets, &NoOpMetricsCollector)
            .await
            .unwrap();
        let mut part_pairs: Vec<(lance_index::vector::graph::OrderedFloat, u64)> = scored[DIST_COL]
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .copied()
            .zip(
                scored[ROW_ID]
                    .as_primitive::<UInt64Type>()
                    .values()
                    .iter()
                    .copied(),
            )
            .filter(|(d, _)| !d.is_nan())
            .map(|(d, id)| (d.into(), id))
            .collect();
        part_pairs.sort_unstable();
        part_pairs.truncate(k);
        ref_rows.extend(part_pairs);
    }
    ref_rows.sort_unstable();
    ref_rows.truncate(k);
    let expected: Vec<(u64, u32)> = ref_rows
        .into_iter()
        .map(|(d, id)| (id, d.0.to_bits()))
        .collect();

    // 1. Uncached chunked path (`LanceCache::no_cache()`).
    let mut uncached = dataset.clone();
    uncached.index_cache = Arc::new(DSIndexCache(LanceCache::no_cache()));
    let mut scan_uncached = uncached.scan();
    scan_uncached
        .nearest("vec", &query_vec, k)
        .unwrap()
        .nprobes(4)
        .quantized_refine(factor)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    let res_uncached = scan_uncached.try_into_batch().await.unwrap();
    assert_eq!(batch_ids_and_dist_bits(&res_uncached), expected);

    // 2. Parallel fused path (`query_parallelism > 1`).
    let mut scan_parallel = uncached.scan();
    scan_parallel
        .nearest("vec", &query_vec, k)
        .unwrap()
        .nprobes(4)
        .quantized_refine(factor)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    scan_parallel.query_parallelism(4);
    let res_parallel = scan_parallel.try_into_batch().await.unwrap();
    assert_eq!(batch_ids_and_dist_bits(&res_parallel), expected);

    // 3. Cached same-key concurrency (single-flight) + warm hit.
    let before = refinement_cache_activity(&dataset).await;
    let futs = (0..6).map(|_| {
        let ds = dataset.clone();
        let qv = query_vec.clone();
        async move {
            let mut scan = ds.scan();
            scan.nearest("vec", &qv, k)
                .unwrap()
                .nprobes(4)
                .quantized_refine(factor)
                .with_row_id()
                .project(&[ROW_ID])
                .unwrap();
            scan.try_into_batch().await.unwrap()
        }
    });
    let concurrent = futures::future::join_all(futs).await;
    for batch in &concurrent {
        assert_eq!(batch_ids_and_dist_bits(batch), expected);
    }
    let after_concurrent = refinement_cache_activity(&dataset).await;
    assert!(
        after_concurrent.loads_succeeded - before.loads_succeeded <= part_ids.len() as u64,
        "concurrent identical-key misses should coalesce via single-flight: before={before:?} after={after_concurrent:?}"
    );

    let mut scan_hit = dataset.scan();
    scan_hit
        .nearest("vec", &query_vec, k)
        .unwrap()
        .nprobes(4)
        .quantized_refine(factor)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    let res_hit = scan_hit.try_into_batch().await.unwrap();
    let after_hit = refinement_cache_activity(&dataset).await;
    assert_eq!(batch_ids_and_dist_bits(&res_hit), expected);
    assert_eq!(after_hit.loads_started, after_concurrent.loads_started);
    assert!(after_hit.hits > after_concurrent.hits);
}

#[tokio::test]
async fn test_fused_ivf_rq_quantized_refine_empty_segment_skips_partition_loads() {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    // Append a second fragment with disjoint `i` values so we can build two
    // physical IVF_RQ segments where a filter matches only segment 0.
    fixture.append_new_data().await.unwrap();
    let fragments = fixture.dataset.get_fragments();
    assert!(fragments.len() >= 2);
    let frag0 = fragments[0].id() as u32;
    let frag1 = fragments[1].id() as u32;
    let params = VectorIndexParams::ivf_rq(2, 5, MetricType::L2);
    let seg0 = fixture
        .dataset
        .create_index_builder(&["vec"], IndexType::Vector, &params)
        .name("vec_idx".to_string())
        .fragments(vec![frag0])
        .execute_uncommitted()
        .await
        .unwrap();
    let seg1 = fixture
        .dataset
        .create_index_builder(&["vec"], IndexType::Vector, &params)
        .name("vec_idx".to_string())
        .fragments(vec![frag1])
        .execute_uncommitted()
        .await
        .unwrap();
    fixture
        .dataset
        .commit_existing_index_segments("vec_idx", "vec", vec![seg0, seg1])
        .await
        .unwrap();

    // Use a fresh empty index cache so every partition load increments parts_loaded.
    let mut ds = fixture.dataset.clone();
    ds.index_cache = Arc::new(DSIndexCache(LanceCache::no_cache()));

    let query_vec = Float32Array::from(vec![0.25_f32; 32]);
    let stats = Arc::new(Mutex::new(ExecutionSummaryCounts::default()));
    let captured = stats.clone();
    let mut scan = ds.scan();
    scan.nearest("vec", &query_vec, 5)
        .unwrap()
        .nprobes(2)
        .quantized_refine(4)
        .prefilter(true)
        .filter("i < 20")
        .unwrap()
        .project(&["i"])
        .unwrap()
        .with_row_id()
        .scan_stats_callback(Arc::new(move |summary| {
            *captured.lock().unwrap() = summary.clone();
        }));
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 5);
    assert!(
        batch["i"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .all(|&v| v < 20)
    );
    // Segment 0 has 2 partitions; segment 1 has 0 matching rows and must load 0 partitions.
    let summary = stats.lock().unwrap();
    assert!(
        summary.parts_loaded <= 2,
        "unmatched segment should load 0 partitions, got parts_loaded={}",
        summary.parts_loaded
    );
}

#[tokio::test]
async fn test_fused_ivf_rq_quantized_refine_fri_remap_across_32_row_boundary() {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    // Single-partition IVF_RQ index so row removals at 28..36 cross the 32-row
    // packed FastScan / remainder-tail boundary after compaction + FRI remap.
    let params = VectorIndexParams::ivf_rq(1, 5, MetricType::L2);
    fixture
        .dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
    let pre_index_meta = fixture
        .dataset
        .load_indices_by_name("vec_idx")
        .await
        .unwrap();
    let pre_uuid = pre_index_meta[0].uuid;
    let pre_frags = pre_index_meta[0]
        .fragment_bitmap
        .clone()
        .expect("index must have fragment_bitmap");
    let pre_live_frags: Vec<u64> = fixture.dataset.fragments().iter().map(|f| f.id).collect();

    fixture.dataset.delete("i >= 28 AND i < 36").await.unwrap();
    compact_files(
        &mut fixture.dataset,
        CompactionOptions {
            defer_index_remap: true,
            materialize_deletions: true,
            materialize_deletions_threshold: 0.0,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    let post_index_meta = fixture
        .dataset
        .load_indices_by_name("vec_idx")
        .await
        .unwrap();
    assert_eq!(
        post_index_meta[0].uuid, pre_uuid,
        "defer_index_remap compaction must preserve the original index UUID"
    );
    assert!(
        fixture
            .dataset
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .is_some(),
        "defer_index_remap compaction must create a Fragment Reuse Index"
    );
    let post_live_frags: Vec<u64> = fixture.dataset.fragments().iter().map(|f| f.id).collect();
    assert_ne!(
        post_live_frags, pre_live_frags,
        "compaction must rewrite live fragments so FRI remaps pre-compaction row addresses"
    );
    let _ = pre_frags;

    let query_vec = Float32Array::from(vec![0.11_f32; 32]);
    let k = 10usize;
    let factor = 4u32;

    // Compare fused cached/uncached paths against un-fused VectorIndex calls on the same FRI partition.
    let index_meta = fixture
        .dataset
        .load_indices_by_name("vec_idx")
        .await
        .unwrap();
    let raw_index = fixture
        .dataset
        .open_vector_index("vec", &index_meta[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let query_array: ArrayRef = Arc::new(query_vec.clone());
    let coarse_q = Query {
        column: "vec".to_string(),
        key: query_array.clone(),
        k,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 1,
        maximum_nprobes: Some(1),
        search_effort: 1.0,
        ef: None,
        refine_factor: None,
        metric_type: Some(MetricType::L2),
        use_index: true,
        query_parallelism: 0,
        dist_q_c: 0.0,
        approx_mode: ApproxMode::Fast,
        rq_graph_scoring: Default::default(),
        segment_ef: Default::default(),
    };
    let (_, q_c_dists) = raw_index.find_partitions(&coarse_q).unwrap();
    let mut coarse_q = coarse_q;
    coarse_q.dist_q_c = q_c_dists.value(0);
    let discovered = raw_index
        .search_in_partition_with_candidates(
            0,
            &coarse_q,
            Arc::new(lance_index::prefilter::NoFilter),
            &NoOpMetricsCollector,
            k * factor as usize,
        )
        .await
        .unwrap();
    let offsets: Vec<u32> = discovered
        .candidates
        .iter()
        .map(|c| c.offset_in_partition)
        .collect();
    let mut score_q = coarse_q.clone();
    score_q.approx_mode = ApproxMode::Normal;
    let scored = raw_index
        .score_partition_candidates(0, &score_q, &offsets, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut ref_pairs: Vec<(lance_index::vector::graph::OrderedFloat, u64)> = scored[DIST_COL]
        .as_primitive::<Float32Type>()
        .values()
        .iter()
        .copied()
        .zip(
            scored[ROW_ID]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied(),
        )
        .filter(|(d, _)| !d.is_nan())
        .map(|(d, id)| (d.into(), id))
        .collect();
    ref_pairs.sort_unstable();
    ref_pairs.truncate(k);
    let expected: Vec<(u64, u32)> = ref_pairs
        .into_iter()
        .map(|(d, id)| (id, d.0.to_bits()))
        .collect();

    let mut scan_cached = fixture.dataset.scan();
    scan_cached
        .nearest("vec", &query_vec, k)
        .unwrap()
        .nprobes(1)
        .quantized_refine(factor)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    let res_cached = scan_cached.try_into_batch().await.unwrap();
    let got_cached = batch_ids_and_dist_bits(&res_cached);
    assert_eq!(got_cached, expected);
    assert!(
        got_cached
            .iter()
            .all(|(row_addr, _)| post_live_frags.contains(&(*row_addr >> 32))),
        "returned row addresses must be remapped by FRI into post-compaction fragments {post_live_frags:?}"
    );

    let mut uncached = fixture.dataset.clone();
    uncached.index_cache = Arc::new(DSIndexCache(LanceCache::no_cache()));
    let mut scan_uncached = uncached.scan();
    scan_uncached
        .nearest("vec", &query_vec, k)
        .unwrap()
        .nprobes(1)
        .quantized_refine(factor)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap();
    let res_uncached = scan_uncached.try_into_batch().await.unwrap();
    assert_eq!(batch_ids_and_dist_bits(&res_uncached), expected);
}

#[tokio::test]
async fn test_fused_ivf_rq_quantized_refine_late_search_stops_per_partition() {
    let mut fixture = TestVectorDataset::new(LanceFileVersion::Stable, false)
        .await
        .unwrap();
    let params = VectorIndexParams::ivf_rq(4, 5, MetricType::L2);
    fixture
        .dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
    let query_vec = Float32Array::from(vec![0.19_f32; 32]);

    // Inspect ordered partition sizes so we pick `k = p0_size + 1`, guaranteeing
    // initial_search (minimum_nprobes=1) returns `< k` rows, late_search probes
    // exactly 1 extra partition to satisfy `k`, and skips remaining partitions
    // (`partitions_searched == 2 < maximum_nprobes = 4`).
    let index_meta = fixture.dataset.load_indices().await.unwrap();
    let raw_index = fixture
        .dataset
        .open_vector_index("vec", &index_meta[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let probe_q = Query {
        column: "vec".to_string(),
        key: Arc::new(query_vec.clone()),
        k: 1,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 4,
        maximum_nprobes: Some(4),
        search_effort: 1.0,
        ef: None,
        refine_factor: None,
        metric_type: Some(MetricType::L2),
        use_index: true,
        query_parallelism: 0,
        dist_q_c: 0.0,
        approx_mode: ApproxMode::Fast,
        rq_graph_scoring: Default::default(),
        segment_ef: Default::default(),
    };
    let (ordered_parts, _) = raw_index.find_partitions(&probe_q).unwrap();
    assert!(
        ordered_parts.len() >= 4,
        "expected >= 4 IVF_RQ partitions, got {}",
        ordered_parts.len()
    );
    let p0_size = raw_index.partition_size(ordered_parts.value(0) as usize);
    let p1_size = raw_index.partition_size(ordered_parts.value(1) as usize);
    assert!(
        p0_size > 0 && p1_size > 0,
        "expected non-empty first two partitions, got p0={p0_size}, p1={p1_size}"
    );
    let k = p0_size + 1;

    // First run (cache miss): minimum_nprobes=1 yields p0_size < k rows, so
    // late_search must probe partition 1 to reach >= k and stop before 2 & 3.
    let stats_miss = Arc::new(Mutex::new(ExecutionSummaryCounts::default()));
    let cap = stats_miss.clone();
    let mut scan = fixture.dataset.scan();
    scan.nearest("vec", &query_vec, k)
        .unwrap()
        .minimum_nprobes(1)
        .maximum_nprobes(4)
        .search_effort(0.0)
        .unwrap()
        .quantized_refine(2)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap()
        .scan_stats_callback(Arc::new(move |s| {
            *cap.lock().unwrap() = s.clone();
        }));
    let first = scan.try_into_batch().await.unwrap();
    assert_eq!(first.num_rows(), k);
    assert_eq!(
        stats_miss
            .lock()
            .unwrap()
            .all_counts
            .get("partitions_searched"),
        Some(&2),
        "late_search must probe 1 extra partition (total 2 < 4) once k is satisfied"
    );

    // Repeat run (cache hit): bit-identical results and still stops at 2 partitions.
    let stats_hit = Arc::new(Mutex::new(ExecutionSummaryCounts::default()));
    let cap_hit = stats_hit.clone();
    let mut scan_hit = fixture.dataset.scan();
    scan_hit
        .nearest("vec", &query_vec, k)
        .unwrap()
        .minimum_nprobes(1)
        .maximum_nprobes(4)
        .search_effort(0.0)
        .unwrap()
        .quantized_refine(2)
        .with_row_id()
        .project(&[ROW_ID])
        .unwrap()
        .scan_stats_callback(Arc::new(move |s| {
            *cap_hit.lock().unwrap() = s.clone();
        }));
    let second = scan_hit.try_into_batch().await.unwrap();
    assert_eq!(
        batch_ids_and_dist_bits(&second),
        batch_ids_and_dist_bits(&first)
    );
    assert_eq!(
        stats_hit
            .lock()
            .unwrap()
            .all_counts
            .get("partitions_searched"),
        Some(&2),
        "cached repeat must also stop after 2 partitions (< 4)"
    );
}

#[tokio::test]
async fn test_flat_search_treats_element_nulls_as_zero() {
    let child = Float32Array::new(
        ScalarBuffer::from(vec![
            1.0, 0.0, 0.0, 0.0, 1.0, -50.0, 0.0, 0.0, 1.0, 100.0, 0.0, 0.0,
        ]),
        Some(NullBuffer::from(vec![
            true, false, true, true, true, false, true, true, true, false, true, true,
        ])),
    );
    let item_field = Arc::new(ArrowField::new("item", DataType::Float32, true));
    let vectors = FixedSizeListArray::try_new(item_field, 4, Arc::new(child), None).unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("vec", vectors.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0, 1, 2])), Arc::new(vectors)],
    )
    .unwrap();

    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let query = Float32Array::from(vec![1.0f32, 0.0, 0.0, 0.0]);
    let mut scanner = ds.scan();
    scanner.nearest("vec", &query, 3).unwrap();
    let result = scanner.try_into_batch().await.unwrap();
    let distances = result[DIST_COL].as_primitive::<Float32Type>();
    assert_eq!(distances.values().as_ref(), &[0.0, 0.0, 0.0]);
}

#[tokio::test]
async fn test_cosine_ivf_indexes_treat_element_nulls_as_zero() {
    let dim = 4usize;
    let total_rows = 260usize;
    let item_field = Arc::new(ArrowField::new("item", DataType::Float32, true));
    let vec_type = DataType::FixedSizeList(item_field.clone(), dim as i32);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("vec", vec_type, true),
    ]));

    let mid = total_rows / 2;
    let make_batch = |start: usize, end: usize| {
        let mut raw = Vec::with_capacity((end - start) * dim);
        let mut valid = Vec::with_capacity((end - start) * dim);
        for i in start..end {
            match i {
                0 => {
                    // Row 0: logical zero vector with garbage behind null.
                    raw.extend_from_slice(&[0.0, 100.0, 0.0, 0.0]);
                    valid.extend_from_slice(&[true, false, true, true]);
                }
                1 => {
                    // Row 1: logical [1, 0, 0, 0] with garbage behind null.
                    raw.extend_from_slice(&[1.0, 100.0, 0.0, 0.0]);
                    valid.extend_from_slice(&[true, false, true, true]);
                }
                2 => {
                    // Row 2: logical [1, 0, 0, 0] with NaN behind null.
                    raw.extend_from_slice(&[1.0, f32::NAN, 0.0, 0.0]);
                    valid.extend_from_slice(&[true, false, true, true]);
                }
                _ => {
                    let t = (i as f32) * 0.017;
                    raw.extend_from_slice(&[0.2, 0.2, 0.6 + 0.3 * t.sin(), 0.6 + 0.3 * t.cos()]);
                    valid.extend_from_slice(&[true, true, true, true]);
                }
            }
        }
        let child = Float32Array::new(ScalarBuffer::from(raw), Some(NullBuffer::from(valid)));
        let vectors =
            FixedSizeListArray::try_new(item_field.clone(), dim as i32, Arc::new(child), None)
                .unwrap();
        let ids = Int32Array::from_iter_values(start as i32..end as i32);
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(vectors)]).unwrap()
    };
    let batches = vec![make_batch(0, mid), make_batch(mid, total_rows)];

    let cases: Vec<(&str, VectorIndexParams, &[Option<u32>])> = vec![
        (
            "ivf_flat",
            VectorIndexParams::ivf_flat(1, MetricType::Cosine),
            &[None, Some(1)],
        ),
        (
            "ivf_sq",
            VectorIndexParams::with_ivf_sq_params(
                MetricType::Cosine,
                IvfBuildParams::new(1),
                SQBuildParams::default(),
            ),
            &[None, Some(1)],
        ),
        (
            "ivf_hnsw_sq",
            VectorIndexParams::with_ivf_hnsw_sq_params(
                MetricType::Cosine,
                IvfBuildParams::new(1),
                HnswBuildParams::default().num_edges(4).ef_construction(16),
                SQBuildParams::default(),
            ),
            &[None, Some(1)],
        ),
        (
            "ivf_pq",
            VectorIndexParams::with_ivf_pq_params(
                MetricType::Cosine,
                IvfBuildParams::new(1),
                PQBuildParams::new(2, 4),
            ),
            &[Some(50)],
        ),
    ];

    let q_y = Float32Array::from(vec![0.0f32, 1.0, 0.0, 0.0]);
    let q_x = Float32Array::from(vec![1.0f32, 0.0, 0.0, 0.0]);

    for (name, params, refines) in cases {
        let mut ds = Dataset::write(
            RecordBatchIterator::new(batches.clone().into_iter().map(Ok), schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        ds.create_index(&["vec"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();

        for &refine in refines {
            let mut scan_y = ds.scan();
            scan_y.nearest("vec", &q_y, 5).unwrap().nprobes(1);
            if let Some(factor) = refine {
                scan_y.refine(factor);
            }
            let res_y = scan_y.try_into_batch().await.unwrap();
            let got_ids = res_y["id"].as_primitive::<Int32Type>().values();
            assert_eq!(got_ids.len(), 5, "{name} refine={refine:?}");
            assert!(
                got_ids.iter().all(|&id| id >= 3),
                "{name} refine={refine:?}: unexpected ids {got_ids:?}"
            );

            let mut scan_x = ds.scan();
            scan_x.nearest("vec", &q_x, 2).unwrap().nprobes(1);
            if let Some(factor) = refine {
                scan_x.refine(factor);
            }
            let res_x = scan_x.try_into_batch().await.unwrap();
            let mut got_x: Vec<i32> = res_x["id"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .collect();
            got_x.sort();
            assert_eq!(got_x, vec![1, 2], "{name} refine={refine:?}");
            let dists_x = res_x[DIST_COL].as_primitive::<Float32Type>().values();
            assert!(
                dists_x.iter().all(|&d| d < 1e-4),
                "{name} refine={refine:?}: unexpected distances {dists_x:?}"
            );
        }
    }
}

#[rstest]
#[case::sq(IndexType::IvfSq)]
#[case::rq(IndexType::IvfRq)]
#[case::hnsw_flat(IndexType::IvfHnswFlat)]
#[case::hnsw_sq(IndexType::IvfHnswSq)]
#[tokio::test]
async fn test_cosine_zero_query_returns_empty(#[case] index: IndexType) {
    let fx = Box::pin(single_partition_fixture_with_metric(
        index,
        MetricType::Cosine,
        true,
    ))
    .await;
    let q0 = Float32Array::from(vec![0.0_f32; 32]);
    let qv = Float32Array::from_iter_values((1..=32).map(|d| d as f32));
    let mixed_vals = [0.0; 32].into_iter().chain(qv.values().iter().copied());
    let fsl = |a: Float32Array| FixedSizeListArray::try_new_from_values(a, 32).unwrap();
    let mixed = fsl(Float32Array::from_iter_values(mixed_vals));
    let all0 = fsl(Float32Array::from(vec![0.0; 64]));
    let run = async |key: &dyn Array, dr: bool| {
        let mut s = fx.dataset.scan();
        s.nearest("vec", key, 5).unwrap().nprobes(1);
        if dr {
            s.distance_range(Some(0.0), Some(2.0));
        }
        s.try_into_batch().await.unwrap()
    };
    let i32s = |b: &RecordBatch, c: &str| b[c].as_primitive::<Int32Type>().values().to_vec();
    let (s0, sr) = (run(&q0, false).await, run(&q0, true).await);
    assert_eq!((s0.num_rows(), sr.num_rows()), (0, 0));
    let (valid, mb, zb) = (
        run(&qv, false).await,
        run(&mixed, false).await,
        run(&all0, false).await,
    );
    assert_query_index_field(&mb);
    assert_eq!(i32s(&mb, QUERY_INDEX_COL), vec![1; 5]);
    assert_eq!(i32s(&mb, "i"), i32s(&valid, "i"));
    assert_query_index_field(&zb);
    assert_eq!(zb.num_rows(), 0);
    assert_eq!((s0.schema(), zb.schema()), (valid.schema(), mb.schema()));
    // HNSW plans each query alone when it refines, and the plans must share one schema.
    let mut s = fx.dataset.scan();
    s.nearest("vec", &mixed, 5).unwrap().nprobes(1).refine(2);
    let refined = s.try_into_batch().await.unwrap();
    assert_eq!(i32s(&refined, QUERY_INDEX_COL), vec![1; 5]);
}

#[tokio::test]
async fn test_cosine_zero_query_prefilter_multivec_and_types() {
    use arrow_array::{Float16Array, Float64Array};
    use half::f16;

    // Selective prefilter with low search_effort (unseen-row shortcut returns +inf on main).
    let mut pf = Box::pin(TestVectorDataset::new(LanceFileVersion::Stable, true))
        .await
        .unwrap();
    let (bt, flat) = (
        ScalarIndexParams::default(),
        VectorIndexParams::ivf_flat(8, MetricType::Cosine),
    );
    let d = &mut pf.dataset;
    Box::pin(d.create_index(&["i"], IndexType::BTree, None, &bt, true))
        .await
        .unwrap();
    Box::pin(d.create_index(&["vec"], IndexType::Vector, None, &flat, true))
        .await
        .unwrap();
    let q0 = Float32Array::from(vec![0.0_f32; 32]);
    let mv_vals = [0.0; 32].into_iter().chain((1..=32).map(|x| x as f32));
    let mx = FixedSizeListArray::try_new_from_values(Float32Array::from_iter_values(mv_vals), 32)
        .unwrap();
    for (key, n) in [(&q0 as &dyn Array, 0), (&mx as &dyn Array, 3)] {
        let mut s = d.scan();
        s.nearest("vec", key, 5)
            .unwrap()
            .minimum_nprobes(1)
            .maximum_nprobes(8);
        s.search_effort(0.0)
            .unwrap()
            .prefilter(true)
            .filter("i < 3")
            .unwrap();
        let b = s.try_into_batch().await.unwrap();
        assert_eq!(b.num_rows(), n);
        if n > 0 {
            assert_eq!(
                b[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
                &[1; 3]
            );
        }
    }

    // Tiny nonzero f16/f64 norms and IVF_HNSW_SQ multivector on one dataset.
    let raw: Vec<f32> = (0..128 * 16).map(|i| (i % 19 + 1) as f32).collect();
    let v16 = FixedSizeListArray::try_new_from_values(
        Float16Array::from_iter_values(raw.iter().copied().map(f16::from_f32)),
        16,
    )
    .unwrap();
    let v64 = FixedSizeListArray::try_new_from_values(
        Float64Array::from_iter_values(raw.iter().copied().map(f64::from)),
        16,
    )
    .unwrap();
    let mf = FixedSizeListArray::try_new_from_values(Float32Array::from(raw), 8).unwrap();
    let it = Arc::new(ArrowField::new("item", mf.data_type().clone(), true));
    let mv = ListArray::try_new(
        it,
        OffsetBuffer::from_lengths(vec![2; 128]),
        Arc::new(mf),
        None,
    )
    .unwrap();
    let fld = |n, dt: &DataType| ArrowField::new(n, dt.clone(), false);
    let sc = Arc::new(ArrowSchema::new(vec![
        fld("v16", v16.data_type()),
        fld("v64", v64.data_type()),
        fld("mv", mv.data_type()),
    ]));
    let cols: Vec<ArrayRef> = vec![Arc::new(v16), Arc::new(v64), Arc::new(mv)];
    let rdr = RecordBatchIterator::new([Ok(RecordBatch::try_new(sc.clone(), cols).unwrap())], sc);
    let mut ds = Box::pin(Dataset::write(rdr, "memory://", None))
        .await
        .unwrap();
    let (ivf, sqp) = (IvfBuildParams::new(1), SQBuildParams::default());
    let sq = VectorIndexParams::with_ivf_sq_params(MetricType::Cosine, ivf.clone(), sqp.clone());
    let hnsw = HnswBuildParams::default().num_edges(4).ef_construction(16);
    let hsq = VectorIndexParams::with_ivf_hnsw_sq_params(MetricType::Cosine, ivf, hnsw, sqp);
    for (col, p) in [("v16", &sq), ("v64", &sq), ("mv", &hsq)] {
        Box::pin(ds.create_index(&[col], IndexType::Vector, None, p, false))
            .await
            .unwrap();
    }
    let rows = async |col: &str, key: &dyn Array| {
        let mut s = ds.scan();
        s.nearest(col, key, 5).unwrap().nprobes(1);
        s.try_into_batch().await.unwrap().num_rows()
    };
    let z16 = Float16Array::from(vec![f16::ZERO; 16]);
    let t16 = Float16Array::from(vec![f16::from_bits(1); 16]);
    let z64 = Float64Array::from(vec![0.0_f64; 16]);
    let t64 = Float64Array::from(vec![1e-50_f64; 16]);
    assert_eq!((rows("v16", &z16).await, rows("v16", &t16).await), (0, 5));
    assert_eq!((rows("v64", &z64).await, rows("v64", &t64).await), (0, 5));
    for (vals, n) in [
        (vec![0.0_f32; 16], 0),
        ([0.0_f32; 8].into_iter().chain([1.0_f32; 8]).collect(), 0),
        (vec![1.0_f32; 16], 5),
    ] {
        let q = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), 8).unwrap();
        assert_eq!(rows("mv", &q).await, n);
    }
}

async fn make_named_vector_indices_dataset() -> Dataset {
    // Vectors chosen so L2 and Cosine rank differently for query [2.0, 0.0, 0.0, 0.0]:
    // - id 0: [1.9, 0.2, 0.0, 0.0] -> closest by L2, slightly off-axis
    // - id 1: [10.0, 0.0, 0.0, 0.0] -> exact same direction (cosine=0), far by L2
    // Remaining rows populate two fragments for multi-fragment coverage.
    let mut vec_vals: Vec<f32> = Vec::with_capacity(16 * 4);
    let mut vec2_vals: Vec<f32> = Vec::with_capacity(16 * 4);
    let mut texts = Vec::with_capacity(16);
    for i in 0..16 {
        let v = match i {
            0 => [1.9_f32, 0.2, 0.0, 0.0],
            1 => [10.0_f32, 0.0, 0.0, 0.0],
            _ => [0.5_f32, (i as f32) + 1.0, 0.0, 0.0],
        };
        vec_vals.extend_from_slice(&v);
        vec2_vals.extend_from_slice(&[v[0] * 2.0, v[1], 1.0, 0.0]);
        texts.push(if i % 2 == 0 { "hello" } else { "hello world" });
    }
    let ids = Int32Array::from_iter_values(0..16);
    let vec_col = FixedSizeListArray::try_new_from_values(Float32Array::from(vec_vals), 4).unwrap();
    let vec2_col =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec2_vals), 4).unwrap();
    let text_col = StringArray::from(texts);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("vec", vec_col.data_type().clone(), false),
        ArrowField::new("vec2", vec2_col.data_type().clone(), false),
        ArrowField::new("text", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(ids),
            Arc::new(vec_col),
            Arc::new(vec2_col),
            Arc::new(text_col),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 8,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(ds.get_fragments().len(), 2);

    let ivf = IvfBuildParams::new(1);
    let l2_flat = VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf.clone());
    let l2_sq = VectorIndexParams::with_ivf_sq_params(
        MetricType::L2,
        ivf.clone(),
        SQBuildParams::default(),
    );
    let cos_flat = VectorIndexParams::with_ivf_flat_params(MetricType::Cosine, ivf);
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("idx_l2_flat".into()),
        &l2_flat,
        false,
    )
    .await
    .unwrap();
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("idx_l2_sq".into()),
        &l2_sq,
        false,
    )
    .await
    .unwrap();
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("idx_cos_flat".into()),
        &cos_flat,
        false,
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        Some("id_btree".into()),
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        Some("text_simple".into()),
        &InvertedIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        Some("text_raw".into()),
        &InvertedIndexParams::default()
            .base_tokenizer("raw".into())
            .stem(false)
            .remove_stop_words(false),
        false,
    )
    .await
    .unwrap();
    ds
}

#[rstest]
#[case::l2_flat("idx_l2_flat", 0, "L2")]
#[case::l2_sq("idx_l2_sq", 0, "L2")]
#[case::cos_flat("idx_cos_flat", 1, "Cosine")]
#[tokio::test]
async fn test_named_vector_index_selects_by_name(
    #[case] index_name: &str,
    #[case] expected_top_id: i32,
    #[case] expected_metric: &str,
) {
    let ds = make_named_vector_indices_dataset().await;
    let query = Float32Array::from(vec![2.0_f32, 0.0, 0.0, 0.0]);

    let mut scan = ds.scan();
    scan.project(&["id"]).unwrap();
    scan.nearest("vec", &query, 3).unwrap().nprobes(1);
    scan.with_vector_index_name(index_name).unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains(&format!("name={index_name}"))
            && plan.contains(&format!("metric={expected_metric}")),
        "expected plan to use {index_name} ({expected_metric}), got:\n{plan}"
    );
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().value(0),
        expected_top_id
    );

    // Quantized refinement only works on the SQ8 index, not the FLAT index.
    let mut qscan = ds.scan();
    qscan
        .nearest("vec", &query, 3)
        .unwrap()
        .nprobes(1)
        .quantized_refine(2);
    qscan.with_vector_index_name(index_name).unwrap();
    if index_name == "idx_l2_sq" {
        let qbatch = qscan.try_into_batch().await.unwrap();
        assert_eq!(qbatch.num_rows(), 3);
    } else {
        let err = qscan.create_plan().await.unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    }
}

#[rstest]
#[case::empty_name("", "empty")]
#[case::missing("missing_idx", "missing_idx")]
#[case::btree_index("id_btree", "not a vector index")]
#[case::fts_index("text_simple", "not a vector index")]
#[tokio::test]
async fn test_named_vector_index_rejects_invalid_names(
    #[case] index_name: &str,
    #[case] expected_msg: &str,
    #[values(false, true)] empty_fragments: bool,
) {
    let ds = make_named_vector_indices_dataset().await;
    let query = Float32Array::from(vec![2.0_f32, 0.0, 0.0, 0.0]);
    let mut scan = ds.scan();
    scan.nearest("vec", &query, 2).unwrap();
    scan.limit(Some(0), None).unwrap();
    if empty_fragments {
        scan.with_fragments(vec![]);
    }
    let err = match scan.with_vector_index_name(index_name) {
        Err(err) => err,
        Ok(_) => scan.create_plan().await.unwrap_err(),
    };
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string().contains(expected_msg),
        "expected '{expected_msg}' in error: {err}"
    );
}

#[tokio::test]
async fn test_named_vector_index_rejects_incompatible_options() {
    let ds = make_named_vector_indices_dataset().await;
    let query = Float32Array::from(vec![2.0_f32, 0.0, 0.0, 0.0]);

    // Wrong column.
    let mut wrong_col = ds.scan();
    wrong_col.nearest("vec2", &query, 2).unwrap();
    wrong_col.with_vector_index_name("idx_cos_flat").unwrap();
    let err = wrong_col.create_plan().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string().contains("idx_cos_flat") && err.to_string().contains("vec2"),
        "{err}"
    );

    // Metric mismatch (even with empty fragments).
    let mut wrong_metric = ds.scan();
    wrong_metric
        .nearest("vec", &query, 2)
        .unwrap()
        .distance_metric(MetricType::L2);
    wrong_metric.with_fragments(vec![]);
    wrong_metric.with_vector_index_name("idx_cos_flat").unwrap();
    let err = wrong_metric.create_plan().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string().contains("Cosine") && err.to_string().contains("L2"),
        "{err}"
    );

    // use_index(false) conflicts with explicit vector index name.
    let mut no_index = ds.scan();
    no_index.nearest("vec", &query, 2).unwrap().use_index(false);
    no_index.with_vector_index_name("idx_cos_flat").unwrap();
    let err = no_index.create_plan().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("use_index=false"), "{err}");

    // No vector query at all.
    let mut no_query = ds.scan();
    no_query.with_vector_index_name("idx_cos_flat").unwrap();
    let err = no_query.create_plan().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("requires a vector query"), "{err}");
}

#[tokio::test]
async fn test_named_vector_index_coverage_fallback_and_fast_search() {
    let mut ds = make_named_vector_indices_dataset().await;

    // Create an untrained (definition-only) Cosine index on `vec`.
    let untrained_params =
        VectorIndexParams::with_ivf_flat_params(MetricType::Cosine, IvfBuildParams::new(1));
    crate::index::CreateIndexBuilder::new(&mut ds, &["vec"], IndexType::Vector, &untrained_params)
        .name("idx_cos_untrained".into())
        .train(false)
        .await
        .unwrap();

    // Append a new fragment (id=100, exact cosine match [20.0, 0.0, 0.0, 0.0]) uncovered by all indices.
    let new_vec = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![20.0_f32, 0.0, 0.0, 0.0, 1.95, 0.05, 0.0, 0.0]),
        4,
    )
    .unwrap();
    let new_vec2 =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0_f32; 8]), 4).unwrap();
    let schema = Arc::new(ArrowSchema::from(ds.schema()));
    let append_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![100, 101])),
            Arc::new(new_vec),
            Arc::new(new_vec2),
            Arc::new(StringArray::from(vec!["hello", "hello world"])),
        ],
    )
    .unwrap();
    ds.append(
        RecordBatchIterator::new(vec![Ok(append_batch)], schema),
        None,
    )
    .await
    .unwrap();
    let tail_frag = ds.get_fragments().last().unwrap().metadata().clone();
    let query = Float32Array::from(vec![2.0_f32, 0.0, 0.0, 0.0]);

    // 1. Partial coverage: non-fast search merges indexed + unindexed tail (id=101 is closer by L2 than id=0).
    let mut partial = ds.scan();
    partial.project(&["id"]).unwrap();
    partial.nearest("vec", &query, 1).unwrap().nprobes(1);
    partial.with_vector_index_name("idx_l2_flat").unwrap();
    let batch = partial.try_into_batch().await.unwrap();
    assert_eq!(batch["id"].as_primitive::<Int32Type>().value(0), 101);

    // Partial coverage with fast_search skips unindexed tail (id=0 wins).
    let mut partial_fast = ds.scan();
    partial_fast.project(&["id"]).unwrap();
    partial_fast
        .nearest("vec", &query, 1)
        .unwrap()
        .nprobes(1)
        .fast_search();
    partial_fast.with_vector_index_name("idx_l2_flat").unwrap();
    let batch = partial_fast.try_into_batch().await.unwrap();
    assert_eq!(batch["id"].as_primitive::<Int32Type>().value(0), 0);

    // 2. Disjoint fragment scope (only unindexed tail): uses named index's metric on flat KNN.
    let mut disjoint_cos = ds.scan();
    disjoint_cos.project(&["id"]).unwrap();
    disjoint_cos
        .with_fragments(vec![tail_frag.clone()])
        .nearest("vec", &query, 1)
        .unwrap();
    disjoint_cos.with_vector_index_name("idx_cos_flat").unwrap();
    let batch = disjoint_cos.try_into_batch().await.unwrap();
    assert_eq!(batch["id"].as_primitive::<Int32Type>().value(0), 100);

    let mut disjoint_l2 = ds.scan();
    disjoint_l2.project(&["id"]).unwrap();
    disjoint_l2
        .with_fragments(vec![tail_frag.clone()])
        .nearest("vec", &query, 1)
        .unwrap();
    disjoint_l2.with_vector_index_name("idx_l2_flat").unwrap();
    let batch = disjoint_l2.try_into_batch().await.unwrap();
    assert_eq!(batch["id"].as_primitive::<Int32Type>().value(0), 101);

    // Disjoint + fast_search returns empty.
    let mut disjoint_fast = ds.scan();
    disjoint_fast
        .with_fragments(vec![tail_frag])
        .nearest("vec", &query, 1)
        .unwrap()
        .fast_search();
    disjoint_fast
        .with_vector_index_name("idx_cos_flat")
        .unwrap();
    assert_eq!(disjoint_fast.try_into_batch().await.unwrap().num_rows(), 0);

    // 3. Empty/untrained (definition-only) named index: flat KNN inherits its Cosine metric;
    // fast_search returns empty.
    let mut empty_cov = ds.scan();
    empty_cov.project(&["id"]).unwrap();
    empty_cov.nearest("vec", &query, 2).unwrap();
    empty_cov
        .with_vector_index_name("idx_cos_untrained")
        .unwrap();
    let batch = empty_cov.try_into_batch().await.unwrap();
    let top_ids: Vec<i32> = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    assert!(
        top_ids.contains(&1) && top_ids.contains(&100),
        "{top_ids:?}"
    );

    let mut empty_cov_fast = ds.scan();
    empty_cov_fast
        .nearest("vec", &query, 2)
        .unwrap()
        .fast_search();
    empty_cov_fast
        .with_vector_index_name("idx_cos_untrained")
        .unwrap();
    assert_eq!(empty_cov_fast.try_into_batch().await.unwrap().num_rows(), 0);
}

#[tokio::test]
async fn test_named_vector_index_with_index_segments_agreement() {
    let ds = make_named_vector_indices_dataset().await;
    let sq_seg = ds.load_indices_by_name("idx_l2_sq").await.unwrap()[0].uuid;
    let flat_seg = ds.load_indices_by_name("idx_l2_flat").await.unwrap()[0].uuid;
    let query = Float32Array::from(vec![2.0_f32, 0.0, 0.0, 0.0]);

    // Matching name and segment UUID succeeds.
    let mut ok_scan = ds.scan();
    ok_scan
        .with_vector_index_name("idx_l2_sq")
        .unwrap()
        .with_index_segments(vec![sq_seg])
        .unwrap()
        .nearest("vec", &query, 2)
        .unwrap();
    let plan = ok_scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("name=idx_l2_sq"), "{plan}");
    assert_eq!(ok_scan.try_into_batch().await.unwrap().num_rows(), 2);

    // Mismatched segment UUID is rejected.
    let mut bad_scan = ds.scan();
    bad_scan
        .with_vector_index_name("idx_l2_sq")
        .unwrap()
        .with_index_segments(vec![flat_seg])
        .unwrap()
        .nearest("vec", &query, 2)
        .unwrap();
    let err = bad_scan.create_plan().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string().contains("idx_l2_flat") && err.to_string().contains("idx_l2_sq"),
        "{err}"
    );
}

#[rstest]
#[case::prefilter(true)]
#[case::postfilter(false)]
#[tokio::test]
async fn test_named_vector_index_with_query_filters(#[case] prefilter: bool) {
    let ds = make_named_vector_indices_dataset().await;
    let query = Arc::new(Float32Array::from(vec![2.0_f32, 0.0, 0.0, 0.0])) as ArrayRef;

    // 1. FTS search with QueryFilter::Vector + both vector and FTS index names.
    let vq = Query {
        column: "vec".to_string(),
        key: query.clone(),
        k: 2,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 1,
        maximum_nprobes: Some(1),
        search_effort: 0.5,
        ef: None,
        refine_factor: None,
        metric_type: None,
        use_index: true,
        query_parallelism: 0,
        dist_q_c: 0.0,
        approx_mode: Default::default(),
        segment_ef: Default::default(),
        rq_graph_scoring: Default::default(),
    };
    let mut scan = ds.scan();
    scan.project(&["id"]).unwrap();
    scan.full_text_search(
        lance_index::scalar::FullTextSearchQuery::new("hello".into())
            .with_column("text".into())
            .unwrap(),
    )
    .unwrap();
    scan.filter_query(crate::dataset::scanner::QueryFilter::Vector(vq.clone()))
        .unwrap();
    scan.prefilter(prefilter);
    scan.with_fts_index_name("text_simple").unwrap();
    scan.with_vector_index_name("idx_cos_flat").unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let ids: Vec<i32> = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    // Under Cosine, id=1 ([10,0,0,0]) is the top neighbor and matches `text_simple` ("hello world").
    assert!(
        ids.contains(&1),
        "expected Cosine neighbor id=1, got {ids:?}"
    );

    // Incompatible metric on QueryFilter::Vector fails even on postfilter.
    let mut bad_vq = vq;
    bad_vq.metric_type = Some(MetricType::L2);
    let mut bad_scan = ds.scan();
    bad_scan
        .full_text_search(
            lance_index::scalar::FullTextSearchQuery::new("hello".into())
                .with_column("text".into())
                .unwrap(),
        )
        .unwrap();
    bad_scan
        .filter_query(crate::dataset::scanner::QueryFilter::Vector(bad_vq))
        .unwrap();
    bad_scan.prefilter(prefilter);
    bad_scan.with_vector_index_name("idx_cos_flat").unwrap();
    let err = bad_scan.create_plan().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string().contains("Cosine") && err.to_string().contains("L2"),
        "{err}"
    );

    // 2. Vector search with QueryFilter::Fts + both vector and FTS index names.
    // Under `text_simple` all rows match "hello"; under Cosine id=1 wins over id=0.
    let mut vf_scan = ds.scan();
    vf_scan.project(&["id"]).unwrap();
    vf_scan
        .nearest("vec", query.as_ref(), 1)
        .unwrap()
        .nprobes(1);
    vf_scan
        .filter_query(crate::dataset::scanner::QueryFilter::Fts(
            lance_index::scalar::FullTextSearchQuery::new("hello".into())
                .with_column("text".into())
                .unwrap(),
        ))
        .unwrap();
    vf_scan.prefilter(prefilter);
    vf_scan.with_fts_index_name("text_simple").unwrap();
    vf_scan.with_vector_index_name("idx_cos_flat").unwrap();
    let batch = vf_scan.try_into_batch().await.unwrap();
    assert_eq!(batch["id"].as_primitive::<Int32Type>().value(0), 1);
}

#[tokio::test]
async fn test_named_vector_index_batch_cross_column_and_multivector() {
    let ds = make_named_vector_indices_dataset().await;

    // Batch nearest uses the named index and displays it in explain_plan.
    let batch_keys = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![2.0_f32, 0.0, 0.0, 0.0, 0.5, 2.0, 0.0, 0.0]),
        4,
    )
    .unwrap();
    let mut batch_scan = ds.scan();
    batch_scan
        .with_vector_index_name("idx_l2_sq")
        .unwrap()
        .nearest("vec", &batch_keys, 2)
        .unwrap()
        .nprobes(1);
    let plan = batch_scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNIvfBatch:") && plan.contains("name=idx_l2_sq"),
        "{plan}"
    );
    assert_eq!(batch_scan.try_into_batch().await.unwrap().num_rows(), 4);

    // Cross-column refinement uses named index for coarse column, flat exact for refine column.
    let query = Float32Array::from(vec![2.0_f32, 0.0, 0.0, 0.0]);
    let mut refine_scan = ds.scan();
    refine_scan
        .with_vector_index_name("idx_l2_sq")
        .unwrap()
        .nearest("vec", &query, 2)
        .unwrap()
        .nprobes(1)
        .refine(2)
        .with_refine_column("vec2", &query, MetricType::L2)
        .unwrap();
    let plan = refine_scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("name=idx_l2_sq"), "{plan}");
    assert_eq!(refine_scan.try_into_batch().await.unwrap().num_rows(), 2);

    // Replacing nearest() retains with_vector_index_name.
    let mut retain_scan = ds.scan();
    retain_scan
        .with_vector_index_name("idx_cos_flat")
        .unwrap()
        .nearest("vec", &query, 1)
        .unwrap()
        .nearest("vec", &query, 2)
        .unwrap()
        .nprobes(1);
    let plan = retain_scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("name=idx_cos_flat"), "{plan}");

    // Multivector WARP selects named index and displays it in explain_plan.
    let mv_values: Vec<f32> = (0..64).map(|i| (i as f32) + 1.0).collect();
    let mv_flat =
        FixedSizeListArray::try_new_from_values(Float32Array::from(mv_values), 4).unwrap();
    let mv_item = Arc::new(ArrowField::new("item", mv_flat.data_type().clone(), true));
    let mv = ListArray::try_new(
        mv_item,
        OffsetBuffer::from_lengths(vec![2; 8]),
        Arc::new(mv_flat),
        None,
    )
    .unwrap();
    let mv_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("mv", mv.data_type().clone(), false),
    ]));
    let mv_batch = RecordBatch::try_new(
        mv_schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..8)), Arc::new(mv)],
    )
    .unwrap();
    let mut mv_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(mv_batch)], mv_schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let ivf = IvfBuildParams::new(1);
    mv_ds
        .create_index(
            &["mv"],
            IndexType::Vector,
            Some("mv_flat".into()),
            &VectorIndexParams::with_ivf_flat_params(MetricType::Cosine, ivf.clone()),
            false,
        )
        .await
        .unwrap();
    mv_ds
        .create_index(
            &["mv"],
            IndexType::Vector,
            Some("mv_sq".into()),
            &VectorIndexParams::with_ivf_sq_params(
                MetricType::Cosine,
                ivf,
                SQBuildParams::default(),
            ),
            false,
        )
        .await
        .unwrap();
    let mv_q = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![1.0_f32, 2.0, 3.0, 4.0]),
        4,
    )
    .unwrap();
    let mut mv_scan = mv_ds.scan();
    mv_scan
        .nearest("mv", &mv_q, 2)
        .unwrap()
        .nprobes(1)
        .with_vector_index_name("mv_sq")
        .unwrap();
    let plan = mv_scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("Warp:") && plan.contains("name=mv_sq"),
        "{plan}"
    );
    assert_eq!(mv_scan.try_into_batch().await.unwrap().num_rows(), 2);
}

#[tokio::test]
async fn test_load_segments_with_index_name_vector() {
    let ds = make_named_vector_indices_dataset().await;

    // Unnamed picks first compatible index.
    let unnamed = crate::index::vector::load_segments_with_index_name(&ds, "vec", None, None)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(unnamed[0].name, "idx_l2_flat");

    // Named picks exact logical index.
    let named_sq = crate::index::vector::load_segments_with_index_name(
        &ds,
        "vec",
        Some(MetricType::L2),
        Some("idx_l2_sq"),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(named_sq[0].name, "idx_l2_sq");

    let named_cos =
        crate::index::vector::load_segments_with_index_name(&ds, "vec", None, Some("idx_cos_flat"))
            .await
            .unwrap()
            .unwrap();
    assert_eq!(named_cos[0].name, "idx_cos_flat");

    // Errors: metric mismatch, wrong column, non-vector, missing, empty.
    for (col, metric, name) in [
        ("vec", Some(MetricType::L2), Some("idx_cos_flat")),
        ("vec2", None, Some("idx_cos_flat")),
        ("vec", None, Some("id_btree")),
        ("vec", None, Some("missing_idx")),
        ("vec", None, Some("")),
    ] {
        let err = crate::index::vector::load_segments_with_index_name(&ds, col, metric, name)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "{col}/{name:?}: {err}"
        );
    }
}

#[tokio::test]
async fn test_named_vector_index_multi_segment_and_nested_column() {
    // 1. Multi-segment logical vector index: frag 0 has id=0 ([1.9, 0.2, 0, 0]),
    // frag 1 has id=8 ([10.0, 0.0, 0.0, 0.0], exact Cosine match for [2, 0, 0, 0]).
    let make_batch = |start_id: i32, first_vec: [f32; 4]| {
        let mut vals = Vec::with_capacity(8 * 4);
        vals.extend_from_slice(&first_vec);
        for i in 1..8 {
            vals.extend_from_slice(&[0.5_f32, (start_id + i) as f32 + 1.0, 0.0, 0.0]);
        }
        let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(vals), 4).unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("vec", fsl.data_type().clone(), false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(start_id..start_id + 8)),
                Arc::new(fsl),
            ],
        )
        .unwrap()
    };

    let b0 = make_batch(0, [1.9, 0.2, 0.0, 0.0]);
    let b1 = make_batch(8, [10.0, 0.0, 0.0, 0.0]);
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b0.clone())], b0.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let ivf = IvfBuildParams::new(1);
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("idx_multi_cos".into()),
        &VectorIndexParams::with_ivf_flat_params(MetricType::Cosine, ivf.clone()),
        false,
    )
    .await
    .unwrap();
    ds.append(
        RecordBatchIterator::new(vec![Ok(b1.clone())], b1.schema()),
        None,
    )
    .await
    .unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    ds.create_index(
        &["vec"],
        IndexType::Vector,
        Some("idx_other_l2".into()),
        &VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf.clone()),
        false,
    )
    .await
    .unwrap();

    let cos_segments = ds.load_indices_by_name("idx_multi_cos").await.unwrap();
    assert_eq!(cos_segments.len(), 2);
    let seg0 = cos_segments
        .iter()
        .find(|s| s.fragment_bitmap.as_ref().is_some_and(|b| b.contains(0)))
        .unwrap()
        .uuid;
    let other_seg = ds.load_indices_by_name("idx_other_l2").await.unwrap()[0].uuid;

    let query = Float32Array::from(vec![2.0_f32, 0.0, 0.0, 0.0]);
    // Full named multi-segment index searches both segments (id=8 in frag 1 wins by Cosine).
    let mut all_segs = ds.scan();
    all_segs.project(&["id"]).unwrap();
    all_segs
        .nearest("vec", &query, 1)
        .unwrap()
        .nprobes(1)
        .with_vector_index_name("idx_multi_cos")
        .unwrap();
    let plan = all_segs.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("name=idx_multi_cos") && plan.contains("deltas=2"),
        "{plan}"
    );
    assert_eq!(
        all_segs.try_into_batch().await.unwrap()["id"]
            .as_primitive::<Int32Type>()
            .value(0),
        8
    );

    // Selecting a single-segment subset belonging to `idx_multi_cos` restricts search to frag 0.
    let mut subset = ds.scan();
    subset.project(&["id"]).unwrap();
    subset
        .nearest("vec", &query, 1)
        .unwrap()
        .nprobes(1)
        .with_vector_index_name("idx_multi_cos")
        .unwrap()
        .with_index_segments(vec![seg0])
        .unwrap();
    let plan = subset.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("name=idx_multi_cos") && plan.contains("deltas=1"),
        "{plan}"
    );
    assert_eq!(
        subset.try_into_batch().await.unwrap()["id"]
            .as_primitive::<Int32Type>()
            .value(0),
        0
    );

    // Mixing one matching segment with a foreign index segment fails validation.
    let mut mixed_segs = ds.scan();
    mixed_segs
        .nearest("vec", &query, 1)
        .unwrap()
        .with_vector_index_name("idx_multi_cos")
        .unwrap()
        .with_index_segments(vec![seg0, other_seg])
        .unwrap();
    let err = mixed_segs.create_plan().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string().contains("idx_other_l2") && err.to_string().contains("idx_multi_cos"),
        "{err}"
    );

    // 2. Nested struct vector column (`nested.vec`) resolves canonical path and validates target.
    let nested_vals = Float32Array::from(vec![
        1.9_f32, 0.2, 0.0, 0.0, // id=0: closest by L2
        10.0, 0.0, 0.0, 0.0, // id=1: closest by Cosine
        0.5, 2.0, 0.0, 0.0, // id=2
        0.5, 3.0, 0.0, 0.0, // id=3
    ]);
    let nested_fsl = FixedSizeListArray::try_new_from_values(nested_vals, 4).unwrap();
    let nested_struct = StructArray::from(vec![(
        Arc::new(ArrowField::new(
            "vec",
            nested_fsl.data_type().clone(),
            false,
        )),
        Arc::new(nested_fsl.clone()) as ArrayRef,
    )]);
    let nested_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("nested", nested_struct.data_type().clone(), false),
        ArrowField::new("other_vec", nested_fsl.data_type().clone(), false),
    ]));
    let nested_batch = RecordBatch::try_new(
        nested_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
            Arc::new(nested_struct),
            Arc::new(nested_fsl),
        ],
    )
    .unwrap();
    let mut nested_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(nested_batch)], nested_schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    nested_ds
        .create_index(
            &["nested.vec"],
            IndexType::Vector,
            Some("nested_l2".into()),
            &VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf.clone()),
            false,
        )
        .await
        .unwrap();
    nested_ds
        .create_index(
            &["nested.vec"],
            IndexType::Vector,
            Some("nested_cos".into()),
            &VectorIndexParams::with_ivf_flat_params(MetricType::Cosine, ivf),
            false,
        )
        .await
        .unwrap();

    let mut nested_scan = nested_ds.scan();
    nested_scan.project(&["id"]).unwrap();
    nested_scan
        .nearest("nested.vec", &query, 1)
        .unwrap()
        .nprobes(1)
        .with_vector_index_name("nested_cos")
        .unwrap();
    let batch = nested_scan.try_into_batch().await.unwrap();
    assert_eq!(batch["id"].as_primitive::<Int32Type>().value(0), 1);

    let mut wrong_nested = nested_ds.scan();
    wrong_nested
        .nearest("other_vec", &query, 1)
        .unwrap()
        .with_vector_index_name("nested_cos")
        .unwrap();
    let err = wrong_nested.create_plan().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string().contains("nested.vec") && err.to_string().contains("other_vec"),
        "{err}"
    );
}
