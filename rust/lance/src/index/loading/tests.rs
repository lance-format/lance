// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::index::tests::support::*;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::dataset::DatasetRuntimeConfig;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::transaction::{Operation, Transaction};
use crate::index::field_dependencies::input_field_ids;
use crate::session::Session;
use crate::utils::test::serializing_cache::SerializingCacheBackend;
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount, copy_test_data_to_tmp};
use all_asserts::assert_ge;
use arrow::array::AsArray;
use arrow::datatypes::{Float32Type, Int32Type, UInt64Type};
use futures::TryStreamExt;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::ROW_ID;
use lance_core::cache::CacheNamespace;
use lance_core::utils::tempfile::TempStrDir;
use lance_datagen::{BatchCount, RowCount, array, gen_batch};
use lance_index::IndexType;
use lance_index::metrics::LocalMetricsCollector;
use lance_index::scalar::BuiltinIndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_index::vector::bq::RQBuildParams;
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_io::storage::BackendWrapper;
use lance_io::storage::{Storage, StorageOptionsAccessor, StorageParams};
use lance_io::utils::tracking_store::IOTracker;
use lance_linalg::distance::DistanceType;
use rstest::rstest;
use tracing::instrument::WithSubscriber;
use tracing_subscriber::fmt::format::FmtSpan;

use crate::index::IndexScanStatisticsOptions;
use crate::index::vector::IndexFileVersion;
use crate::index::vector::ivf::v2::tests::{
    NUM_ROWS, PartitionBypassCacheBackend, append_dataset, generate_test_dataset, ground_truth,
    ivf_partition_cache_keys,
};
use crate::index::vector::{VectorIndexParams, read_segment_partition};

#[tokio::test]
async fn test_cold_ivf_initialization_trace() {
    let data = copy_test_data_to_tmp("v0.30.0_pre_created_at/index_without_created_at").unwrap();
    let dataset = Dataset::open(&data.path_str()).await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    // This older manifest may require type inference while listing indices.
    dataset.session().index_cache.clear().await;
    let trace = tempfile::NamedTempFile::new().unwrap();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_env_filter("off,lance::io_events=info")
        .with_span_events(FmtSpan::CLOSE)
        .with_writer(trace.reopen().unwrap())
        .finish();

    async {
        for _ in 0..2 {
            dataset
                .open_vector_index_from_metadata("vec", &indices[0], &NoOpMetricsCollector)
                .await
                .unwrap();
        }
    }
    .with_subscriber(subscriber)
    .await;

    let output = std::fs::read_to_string(trace.path()).unwrap();
    let mut opens = output
        .lines()
        .filter(|line| line.contains("ivf_index_initialize") && line.contains("close"));
    let cold = opens
        .next()
        .expect("cold open should record initialization");
    for field in [
        "index_reader_us",
        "model_read_us",
        "model_decode_us",
        "quantizer_open_us",
        "resident_open_us",
        "query_state_us",
        "scheduler_requests",
        "scheduler_bytes",
    ] {
        assert!(cold.contains(&format!("{field}=")), "{cold}");
    }
    assert!(opens.next().is_none(), "warm open repeated initialization");
    assert!(output.lines().any(|line| line.contains("prepare_us=")));
}

#[tokio::test]
async fn test_vector_index_open_ticket_cleanup() {
    let opens = VectorIndexOpens::default();
    let key = InternalCacheKey::from_bytes([1; 16]);
    let other_key = InternalCacheKey::from_bytes([2; 16]);
    let owner = opens.ticket(key);
    let guard = owner.state.lock().await;
    let waiting = opens.ticket(key);
    let other = opens.ticket(other_key);
    assert!(other.state.try_lock().is_ok());
    assert!(waiting.state.try_lock().is_err());

    // Cancelling a waiting open leaves the owner's ticket active.
    {
        let mut blocked = Box::pin(waiting.state.lock());
        assert!(futures::poll!(&mut blocked).is_pending());
    }
    drop(waiting);
    assert_eq!(opens.0.lock().unwrap()[&key].callers, 1);

    drop(guard);
    drop(owner);
    assert!(!opens.0.lock().unwrap().contains_key(&key));
    drop(other);
    assert!(opens.0.lock().unwrap().is_empty());
}

#[rstest]
#[case::ivf_rq(VectorIndexParams::ivf_rq(2, 5, DistanceType::Cosine))]
#[case::ivf_flat(VectorIndexParams::with_ivf_flat_params(
    DistanceType::L2,
    IvfBuildParams::new(2),
))]
#[case::ivf_pq(VectorIndexParams::with_ivf_pq_params(
    DistanceType::L2,
    IvfBuildParams::new(2),
    PQBuildParams {
        num_sub_vectors: 4,
        num_bits: 4,
        max_iters: 2,
        ..Default::default()
    },
))]
#[case::ivf_sq(VectorIndexParams::with_ivf_sq_params(
    DistanceType::L2,
    IvfBuildParams::new(2),
    SQBuildParams::default(),
))]
#[case::ivf_hnsw_flat(VectorIndexParams::ivf_hnsw(
    DistanceType::L2,
    IvfBuildParams::new(2),
    HnswBuildParams::default().max_level(1).num_edges(4).ef_construction(16),
))]
#[case::ivf_hnsw_pq(VectorIndexParams::with_ivf_hnsw_pq_params(
    DistanceType::L2,
    IvfBuildParams::new(2),
    HnswBuildParams::default().max_level(1).num_edges(4).ef_construction(16),
    PQBuildParams {
        num_sub_vectors: 4,
        num_bits: 4,
        max_iters: 2,
        ..Default::default()
    },
))]
#[case::ivf_hnsw_rq(VectorIndexParams::with_ivf_hnsw_rq_params(
    DistanceType::Cosine,
    IvfBuildParams::new(2),
    HnswBuildParams::default().max_level(1).num_edges(4).ef_construction(16),
    RQBuildParams::new(5),
))]
#[case::ivf_hnsw_sq(VectorIndexParams::with_ivf_hnsw_sq_params(
    DistanceType::L2,
    IvfBuildParams::new(2),
    HnswBuildParams::default().max_level(1).num_edges(4).ef_construction(16),
    SQBuildParams::default(),
))]
#[tokio::test]
async fn test_concurrent_cold_ivf_open_reads_one_index_state(#[case] params: VectorIndexParams) {
    async fn open_index_from_shared_session(
        uri: &str,
        version: u64,
        index: &IndexMetadata,
        metric_type: DistanceType,
        num_opens: usize,
    ) -> (usize, usize, u64, Vec<usize>) {
        let session = Arc::new(Session::default());
        let mut datasets = Vec::with_capacity(num_opens);
        for _ in 0..num_opens {
            let dataset = DatasetBuilder::from_uri(uri)
                .with_version(version)
                .with_session(session.clone())
                .load()
                .await
                .unwrap();
            datasets.push(dataset);
        }
        let store = &datasets[0].table_state.storage;
        assert!(
            datasets
                .iter()
                .all(|dataset| Arc::ptr_eq(store, &dataset.table_state.storage))
        );
        // Count index opens after the per-task dataset handles are ready.
        store.io_stats_incremental();
        let barrier = tokio::sync::Barrier::new(num_opens);
        let metrics = LocalMetricsCollector::default();
        let partitions = futures::future::join_all(datasets.iter().map(|dataset| {
            let barrier = &barrier;
            let metrics = &metrics;
            async move {
                barrier.wait().await;
                let index = dataset
                    .open_vector_index_from_metadata_for_query("vector", index, metrics)
                    .await
                    .unwrap();
                assert_eq!(index.metric_type(), metric_type);
                index.total_partitions()
            }
        }))
        .await;

        let stats = store.io_stats_incremental();
        let dir = datasets[0]
            .indice_files_dir(index)
            .unwrap()
            .join(index.uuid.to_string());
        let pread_sizes: Vec<_> = stats
            .requests
            .iter()
            .filter(|request| request.path.prefix_matches(&dir))
            .filter_map(|request| request.range.as_ref())
            .map(|range| range.end - range.start)
            .collect();
        (
            metrics.index_loads.load(Ordering::Relaxed),
            pread_sizes.len(),
            pread_sizes.into_iter().sum(),
            partitions,
        )
    }

    let tmp_dir = TempStrDir::default();
    let uri = tmp_dir.as_str();
    let mut dataset = gen_batch()
        .col("vector", array::rand_vec::<Float32Type>(64.into()))
        .into_dataset(uri, FragmentCount::from(2), FragmentRowCount::from(128))
        .await
        .unwrap();
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let version = dataset.version().version;
    let index = dataset.load_indices().await.unwrap()[0].clone();

    let cold = open_index_from_shared_session(uri, version, &index, params.metric_type, 1).await;
    assert_eq!(cold.0, 1);
    assert!(cold.1 > 0 && cold.2 > 0);

    let concurrent =
        open_index_from_shared_session(uri, version, &index, params.metric_type, 9).await;
    assert_eq!(
        (concurrent.0, concurrent.1, concurrent.2),
        (cold.0, cold.1, cold.2),
        "(physical index loads, index preads, index bytes) must match one cold open"
    );
    assert_ne!(cold.3[0], 0);
    assert_eq!(concurrent.3, vec![cold.3[0]; 9]);
}

#[tokio::test]
async fn test_open_logical_vector_index_single_segment_quality_apis() {
    const DIMENSION: i32 = 8;

    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();
    let mut dataset = write_fragmented_vector_dataset(test_uri, DIMENSION).await;
    let params = VectorIndexParams::with_ivf_flat_params(DistanceType::L2, IvfBuildParams::new(2));

    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();

    let logical_index = dataset
        .open_logical_vector_index("vector", "vector_idx")
        .await
        .unwrap();

    assert_eq!(logical_index.name(), "vector_idx");
    assert_eq!(logical_index.column(), "vector");
    assert_eq!(logical_index.num_segments(), 1);
    assert_eq!(logical_index.metadatas().len(), 1);

    let rows_per_segment = logical_index.num_rows_per_segment();
    assert_eq!(rows_per_segment.len(), 1);
    assert_eq!(rows_per_segment[0].1, 400);

    let ivf_view = logical_index.as_ivf().unwrap();
    let partitions_per_segment = ivf_view.num_partitions_per_segment();
    assert_eq!(partitions_per_segment, vec![(rows_per_segment[0].0, 2)]);

    let partition_sizes = ivf_view.partition_sizes();
    assert_eq!(partition_sizes.len(), 1);
    assert_eq!(partition_sizes[0].1.len(), 2);
    assert_eq!(
        partition_sizes[0].1.iter().sum::<usize>(),
        rows_per_segment[0].1 as usize
    );
}

#[tokio::test]
async fn test_open_logical_vector_index_segmented_quality_apis() {
    const DIMENSION: i32 = 8;

    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();
    let mut dataset = write_fragmented_vector_dataset(test_uri, DIMENSION).await;
    let segment_ids =
        create_segmented_vector_index(&mut dataset, "vector_idx", "vector", DIMENSION).await;

    let logical_index = dataset
        .open_logical_vector_index("vector", "vector_idx")
        .await
        .unwrap();

    assert_eq!(logical_index.name(), "vector_idx");
    assert_eq!(logical_index.column(), "vector");
    assert_eq!(logical_index.num_segments(), segment_ids.len());

    let metadata_ids = logical_index
        .metadatas()
        .map(|metadata| metadata.uuid)
        .collect::<HashSet<_>>();
    assert_eq!(
        metadata_ids,
        segment_ids.into_iter().collect::<HashSet<_>>()
    );

    let rows_per_segment = logical_index.num_rows_per_segment();
    assert_eq!(rows_per_segment.len(), logical_index.num_segments());
    assert_eq!(
        rows_per_segment
            .iter()
            .map(|(_, num_rows)| *num_rows)
            .sum::<u64>(),
        400
    );
    assert!(
        rows_per_segment.iter().all(|(_, num_rows)| *num_rows > 0),
        "each segment should contain indexed rows"
    );

    let ivf_view = logical_index.as_ivf().unwrap();
    let partitions_per_segment = ivf_view.num_partitions_per_segment();
    assert!(
        partitions_per_segment
            .iter()
            .all(|(_, num_partitions)| *num_partitions == 2)
    );

    let row_count_by_segment = rows_per_segment.into_iter().collect::<HashMap<_, _>>();
    let stats = dataset
        .index_scan_statistics(
            "vector_idx",
            IndexScanStatisticsOptions::default().with_segment_stats(true),
        )
        .await
        .unwrap();
    let scan_layouts: HashMap<_, _> = stats
        .segments
        .iter()
        .map(|segment| (segment.uuid, segment.ivf.as_ref().unwrap()))
        .collect();
    let partition_sizes = ivf_view.partition_sizes();
    assert_eq!(partition_sizes.len(), logical_index.num_segments());
    for (segment_id, sizes) in partition_sizes {
        let layout = scan_layouts[&segment_id];
        assert_eq!(layout.num_partitions, sizes.len() as u64);
        assert_eq!(
            layout.indexed_vector_entries,
            row_count_by_segment[&segment_id]
        );
        assert_eq!(
            layout.partition_entry_counts,
            sizes.iter().map(|size| *size as u64).collect::<Vec<_>>()
        );
        assert_eq!(sizes.len(), 2);
        assert_eq!(
            sizes.iter().sum::<usize>(),
            row_count_by_segment[&segment_id] as usize
        );
        for (id, size) in sizes.into_iter().enumerate() {
            let rows = read_segment_partition(&dataset, "vector_idx", segment_id, id, false)
                .await
                .unwrap()
                .try_fold(0, |n, batch| async move { Ok(n + batch.num_rows()) })
                .await
                .unwrap();
            assert_eq!(rows, size);
        }
    }

    let (segment_id, count) = partitions_per_segment[0];
    for (name, id, message) in [
        ("other_idx", 0, "does not belong to index 'other_idx'"),
        ("vector_idx", count, "out of range"),
    ] {
        let err = read_segment_partition(&dataset, name, segment_id, id, false)
            .await
            .err()
            .expect("invalid segment or partition must be rejected");
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains(message), "{err}");
        assert!(err.to_string().contains(&segment_id.to_string()), "{err}");
    }
}

#[tokio::test]
async fn test_open_logical_vector_index_rejects_wrong_column() {
    const DIMENSION: i32 = 8;

    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();
    let mut dataset = write_fragmented_vector_dataset(test_uri, DIMENSION).await;
    let params = VectorIndexParams::with_ivf_flat_params(DistanceType::L2, IvfBuildParams::new(2));

    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();

    let err = dataset
        .open_logical_vector_index("id", "vector_idx")
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("does not belong to column 'id'"),
        "unexpected error: {err}"
    );
}

/// A covered scalar index still answers for its keyed column: only the
/// keyed prefix of `fields` must be a single field for `scalar_index_info`
/// to make it eligible for filter pushdown, not the full vector including
/// carried columns. Before this fix, a covered index was silently excluded
/// -- no error, no failing query, just a plan that quietly stopped using it.
#[tokio::test]
async fn test_scalar_index_info_includes_covered_index() {
    let data = gen_batch()
        .col("a", array::step::<Int32Type>())
        .col("b", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(20), BatchCount::from(1));
    let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();
    dataset
        .create_index(
            &["a"],
            IndexType::BTree,
            None,
            &lance_index::scalar::ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();

    crate::utils::test::covering::declare_covering(&mut dataset, "a", "b").await;

    let indices = dataset.load_indices().await.unwrap();
    let segment_info = dataset
        .scalar_index_info_for_segments(indices.as_ref())
        .await
        .unwrap();
    assert!(
        segment_info.get_index("a").is_some(),
        "the released segment helper must retain its one-argument behavior"
    );

    let index_info = dataset.scalar_index_info().await.unwrap();
    assert!(
        index_info.get_index("a").is_some(),
        "a covered index must still be eligible for filter pushdown on its keyed column"
    );
}

async fn list_element_dependency_dataset(padding: bool) -> Dataset {
    let element_type = DataType::Struct(
        vec![
            ArrowField::new("key", DataType::Int32, true),
            ArrowField::new("other", DataType::Float32, true),
        ]
        .into(),
    );
    let mut data = gen_batch();
    if padding {
        data = data.col("padding", array::step::<Int32Type>());
    }
    let data = data
        .col("id", array::step::<Int32Type>())
        .col("objects", array::rand_list(&element_type, false))
        .into_reader_rows(RowCount::from(12), BatchCount::from(1));
    Dataset::write(
        data,
        "memory://",
        Some(crate::dataset::WriteParams {
            max_rows_per_file: 6,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

#[tokio::test]
async fn test_list_element_dependency_fields_preserve_single_input() {
    let mut dataset = list_element_dependency_dataset(false).await;
    let params = ScalarIndexParams::new("listelement".to_string())
        .with_params(&serde_json::json!({"keys": ["key"]}));
    let root = dataset.schema().field("objects").unwrap();
    let fields = vec![root.id, root.children[0].children[0].id];
    let untrained = dataset
        .create_index_builder(&["objects"], IndexType::Scalar, &params)
        .train(false)
        .execute_uncommitted()
        .await
        .unwrap();
    assert_eq!(untrained.fields, fields);
    assert!(untrained.fragment_bitmap.unwrap().is_empty());
    let mut builder = dataset
        .create_index_builder(&["objects"], IndexType::Scalar, &params)
        .name("objects_idx".to_string());
    let staged = builder.execute_uncommitted().await.unwrap();
    assert_eq!(staged.fields, fields);
    dataset
        .commit_existing_index_segments("objects_idx", "objects", vec![staged])
        .await
        .unwrap();

    let index_info = dataset.scalar_index_info().await.unwrap();
    assert!(index_info.get_index("objects").is_some());
    let described = dataset
        .describe_indices(Some(
            lance_index::IndexCriteria::default().for_column("objects"),
        ))
        .await
        .unwrap();
    assert_eq!(described.len(), 1);
    assert_eq!(described[0].field_ids(), [fields[0] as u32]);
    let metadata = dataset.load_indices_by_name("objects_idx").await.unwrap();
    assert_eq!(metadata[0].fields, fields);
    for detailed in [false, true] {
        let stats = dataset
            .index_scan_statistics(
                "objects_idx",
                IndexScanStatisticsOptions::default().with_segment_stats(detailed),
            )
            .await
            .unwrap();
        assert_eq!(stats.keyed_field_ids, [fields[0]]);
    }
    let recovered = crate::index::scalar::load_scalar_segment_params(&dataset, &metadata[0])
        .await
        .unwrap();
    assert!(recovered.index_type.eq_ignore_ascii_case("listelement"));

    let filter = "any_element(objects, 'key >= 0')";
    let mut scanner = dataset.scan();
    scanner.project(&["id"]).unwrap().filter(filter).unwrap();
    let plan = scanner.explain_plan(true).await.unwrap();
    assert!(plan.contains("ListElement("), "{plan}");
    scanner.fast_search();
    let indexed = scanner.try_into_batch().await.unwrap();
    let scanned = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .filter(filter)
        .unwrap()
        .use_scalar_index(false)
        .try_into_batch()
        .await
        .unwrap();
    let sorted_ids = |batch: &arrow_array::RecordBatch| {
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        ids
    };
    assert_eq!(sorted_ids(&indexed), sorted_ids(&scanned));

    // The declaration must pass the input-arity guard before the missing-history check.
    let error =
        crate::dataset::optimize::remapping::remap_column_index(&mut dataset, &["objects"], None)
            .await
            .unwrap_err();
    assert!(
        matches!(error, crate::Error::NotSupported { .. }),
        "{error}"
    );
    assert!(
        error.to_string().contains("Fragment reuse index not found"),
        "{error}"
    );
    dataset
        .optimize_indices(&lance_index::optimize::OptimizeOptions::default())
        .await
        .unwrap();
    let maintained = dataset.load_indices_by_name("objects_idx").await.unwrap();
    assert!(!maintained.is_empty());
    assert!(maintained.iter().all(|segment| segment.fields == fields));
    // Default naming and explicit replacement still recognize the one input.
    let replaced = dataset
        .create_index(&["objects"], IndexType::Scalar, None, &params, true)
        .await
        .unwrap();
    assert_eq!(replaced.name, "objects_idx");
    assert_eq!(replaced.fields, fields);
}

#[tokio::test]
async fn test_initialize_list_element_uses_target_dependency_ids() {
    let mut source = list_element_dependency_dataset(false).await;
    let mut target = list_element_dependency_dataset(true).await;
    let params = ScalarIndexParams::new("listelement".to_string())
        .with_params(&serde_json::json!({"keys": ["key"]}));
    source
        .create_index(&["objects"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();
    target
        .initialize_index(&source, "objects_idx")
        .await
        .unwrap();
    let root = target.schema().field("objects").unwrap();
    let target_fields = vec![root.id, root.children[0].children[0].id];
    let source_fields = source.load_indices_by_name("objects_idx").await.unwrap()[0]
        .fields
        .clone();
    assert_ne!(source_fields, target_fields);
    assert_eq!(
        target.load_indices_by_name("objects_idx").await.unwrap()[0].fields,
        target_fields,
    );
    assert!(
        target
            .scalar_index_info()
            .await
            .unwrap()
            .get_index("objects")
            .is_some()
    );
}

/// A table with a B-tree on `id` and a list-element index on `objects` in the
/// layout experimental releases committed: `fields` holds only the list column,
/// while the details record the key field IDs this build declares as
/// dependencies, so the declaration no longer resolves.
async fn dataset_with_legacy_list_element_index() -> Dataset {
    let mut dataset = list_element_dependency_dataset(true).await;
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    let params = ScalarIndexParams::new("listelement".to_string())
        .with_params(&serde_json::json!({"keys": ["key"]}));
    dataset
        .create_index(&["objects"], IndexType::Scalar, None, &params, false)
        .await
        .unwrap();
    let current = dataset.load_indices_by_name("objects_idx").await.unwrap();
    let list_field = dataset.schema().field("objects").unwrap().id;
    let legacy = current
        .iter()
        .map(|segment| IndexMetadata {
            fields: vec![list_field],
            ..segment.clone()
        })
        .collect::<Vec<_>>();
    assert!(input_field_ids(&legacy[0]).is_err());
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: legacy,
            removed_indices: current,
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();
    dataset
}

#[tokio::test]
async fn test_legacy_list_element_index_stays_listed_and_droppable() {
    let mut dataset = dataset_with_legacy_list_element_index().await;
    let schema = dataset.schema();
    let expected = vec![
        (
            "id_idx".to_string(),
            vec![schema.field("id").unwrap().id as u32],
        ),
        (
            "objects_idx".to_string(),
            vec![schema.field("objects").unwrap().id as u32],
        ),
    ];
    let described = dataset.describe_indices(None).await.unwrap();
    let described = described
        .iter()
        .map(|index| (index.name().to_string(), index.field_ids().to_vec()))
        .collect::<Vec<_>>();
    assert_eq!(described, expected);
    let by_name = dataset
        .describe_indices(Some(
            lance_index::IndexCriteria::default().with_name("objects_idx"),
        ))
        .await
        .unwrap();
    assert_eq!(by_name.len(), 1);
    // It is not offered as an index for its column.
    let for_column = dataset
        .describe_indices(Some(
            lance_index::IndexCriteria::default().for_column("objects"),
        ))
        .await
        .unwrap();
    assert!(for_column.is_empty());

    dataset.drop_index("objects_idx").await.unwrap();
    let remaining = dataset.describe_indices(None).await.unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].name(), "id_idx");
}

#[tokio::test]
async fn test_legacy_list_element_index_does_not_block_index_creation() {
    let mut dataset = dataset_with_legacy_list_element_index().await;
    let btree = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let created = dataset
        .create_index(&["padding"], IndexType::BTree, None, &btree, false)
        .await
        .unwrap();
    assert_eq!(created.name, "padding_idx");
    // The legacy index still owns its name.
    let error = dataset
        .create_index(
            &["padding"],
            IndexType::BTree,
            Some("objects_idx".to_string()),
            &btree,
            true,
        )
        .await
        .unwrap_err();
    assert!(error.to_string().contains("already exists"), "{error}");
}

#[tokio::test]
async fn test_legacy_list_element_index_does_not_block_column_lookup() {
    let dataset = dataset_with_legacy_list_element_index().await;
    // Lookups for other columns pass over the legacy index.
    let unindexed = dataset
        .load_scalar_index(lance_index::IndexCriteria::default().for_column("padding"))
        .await
        .unwrap();
    assert!(unindexed.is_none());
}

#[tokio::test]
async fn test_legacy_list_element_index_does_not_block_maintenance() {
    let mut dataset = dataset_with_legacy_list_element_index().await;
    let batch = dataset.scan().try_into_batch().await.unwrap();
    dataset
        .append(
            arrow_array::RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&lance_index::optimize::OptimizeOptions::default())
        .await
        .unwrap();
    crate::dataset::optimize::compact_files(
        &mut dataset,
        crate::dataset::optimize::CompactionOptions::default(),
        None,
    )
    .await
    .unwrap();
    let id_index = dataset
        .load_scalar_index(lance_index::IndexCriteria::default().for_column("id"))
        .await
        .unwrap();
    assert_eq!(id_index.map(|index| index.name), Some("id_idx".to_string()));
}

#[tokio::test]
async fn test_resolve_index_column() {
    use lance_datagen::{BatchCount, RowCount, array};

    // Create a test dataset with a vector column
    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();

    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<arrow_array::types::Float32Type>(32.into()),
        )
        .into_reader_rows(RowCount::from(100), BatchCount::from(1));

    let mut dataset = Dataset::write(reader, test_uri, None).await.unwrap();

    // Create an index with a custom name
    let params = crate::index::vector::VectorIndexParams::ivf_flat(
        4,
        lance_linalg::distance::MetricType::L2,
    );
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("my_vector_index".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();

    // Reload dataset to get the index metadata
    let dataset = Dataset::open(test_uri).await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    let index_meta = &indices[0];

    // Test 1: Pass the actual column name
    let (field_path, field) = resolve_index_column(dataset.schema(), index_meta, "vector").unwrap();
    assert_eq!(field_path, "vector");
    assert_eq!(field.name, "vector");

    // Test 2: Pass the index name (should resolve to the actual column)
    let (field_path2, field2) =
        resolve_index_column(dataset.schema(), index_meta, "my_vector_index").unwrap();
    assert_eq!(field_path2, "vector");
    assert_eq!(field2.name, "vector");

    // Test 3: Pass a non-existent column name (should fail)
    let result = resolve_index_column(dataset.schema(), index_meta, "nonexistent");
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("does not exist in the schema")
    );
}

#[tokio::test]
async fn test_resolve_index_column_error_cases() {
    use lance_datagen::{BatchCount, RowCount, array};

    // Create a test dataset
    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();

    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<arrow_array::types::Float32Type>(32.into()),
        )
        .into_reader_rows(RowCount::from(100), BatchCount::from(1));

    let mut dataset = Dataset::write(reader, test_uri, None).await.unwrap();

    // Create an index
    let params = crate::index::vector::VectorIndexParams::ivf_flat(
        4,
        lance_linalg::distance::MetricType::L2,
    );
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("my_index".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();

    // Reload dataset
    let dataset = Dataset::open(test_uri).await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let index_meta = &indices[0];

    // Test: Pass a column that doesn't exist and is not the index name
    let result = resolve_index_column(dataset.schema(), index_meta, "nonexistent_column");
    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("does not exist in the schema"),
        "Error message should mention column doesn't exist, got: {}",
        err_msg
    );
}

#[tokio::test]
async fn test_resolve_index_column_nested_field() {
    use arrow_array::{RecordBatch, StructArray};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

    // Create a test dataset with nested struct manually
    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();

    // Create schema with nested structure: data.vector
    let vector_field = ArrowField::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            8,
        ),
        false,
    );
    let struct_field = ArrowField::new(
        "data",
        DataType::Struct(vec![vector_field.clone()].into()),
        false,
    );
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        struct_field,
    ]));

    // Create data
    let id_array = arrow_array::Int32Array::from(vec![1, 2, 3, 4, 5]);

    // Create nested vector data
    let mut vector_values = Vec::new();
    for _ in 0..5 {
        for _ in 0..8 {
            vector_values.push(rand::random::<f32>());
        }
    }
    let vector_array = arrow_array::FixedSizeListArray::try_new_from_values(
        arrow_array::Float32Array::from(vector_values),
        8,
    )
    .unwrap();

    let struct_array = StructArray::from(vec![(
        Arc::new(vector_field),
        Arc::new(vector_array) as arrow_array::ArrayRef,
    )]);

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(id_array), Arc::new(struct_array)],
    )
    .unwrap();

    let reader = Box::new(arrow_array::RecordBatchIterator::new(
        vec![Ok(batch)],
        schema,
    ));

    let mut dataset = Dataset::write(reader, test_uri, None).await.unwrap();

    // Create an index on the nested field
    let params = crate::index::vector::VectorIndexParams::ivf_flat(
        2,
        lance_linalg::distance::MetricType::L2,
    );
    dataset
        .create_index(
            &["data.vector"],
            IndexType::Vector,
            Some("nested_vector_index".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();

    // Reload dataset to get the index metadata
    let dataset = Dataset::open(test_uri).await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    let index_meta = &indices[0];

    // Test 1: Pass the nested field path directly
    let (field_path, field) =
        resolve_index_column(dataset.schema(), index_meta, "data.vector").unwrap();
    assert_eq!(field_path, "data.vector");
    assert_eq!(field.name, "vector");

    // Test 2: Pass the index name, should resolve to the nested field path
    let (field_path2, field2) =
        resolve_index_column(dataset.schema(), index_meta, "nested_vector_index").unwrap();
    assert_eq!(field_path2, "data.vector");
    assert_eq!(field2.name, "vector");

    // Verify the field path is correct for nested access
    assert!(
        field_path2.contains('.'),
        "Field path should contain '.' for nested field"
    );
}

#[rstest]
#[case::v3(IndexFileVersion::V3)]
#[case::legacy(IndexFileVersion::Legacy)]
#[tokio::test]
async fn test_vector_cache_uses_current_storage(#[case] index_version: IndexFileVersion) {
    let test_dir = TempStrDir::default();
    let test_uri = test_dir.as_str();
    let (mut dataset, vectors) = generate_test_dataset::<Float32Type>(test_uri, 0.0..1.0).await;
    append_dataset::<Float32Type>(&mut dataset, NUM_ROWS, 0.0..1.0).await;
    assert_eq!(dataset.get_fragments().len(), 2);

    let params = VectorIndexParams::with_ivf_pq_params(
        DistanceType::L2,
        IvfBuildParams::new(4),
        PQBuildParams::default(),
    )
    .version(index_version.clone())
    .clone();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("credential_rotation_idx".to_owned()),
            &params,
            true,
        )
        .await
        .unwrap();
    let index_meta = dataset
        .load_indices_by_name("credential_rotation_idx")
        .await
        .unwrap()
        .pop()
        .unwrap();
    let query = vectors.value(0);
    let ground_truth = ground_truth(&dataset, "vector", &query, 20, DistanceType::L2).await;

    let cache_backend = Arc::new(PartitionBypassCacheBackend::new());
    let session = Arc::new(crate::session::Session::with_index_cache_backend(
        cache_backend.clone(),
        128 * 1024 * 1024,
        Arc::new(lance_io::storage::StorageRegistry::default()),
    ));
    let dataset = crate::DatasetBuilder::from_uri(test_uri)
        .with_session(session)
        .load()
        .await
        .unwrap();

    let store_params_a = StorageParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([(
                "credential_generation".to_owned(),
                "secret-generation-a".to_owned(),
            )]),
        ))),
        ..Default::default()
    };
    let (store_a, _) = Storage::from_uri_and_params(
        dataset.session().store_registry(),
        dataset.uri(),
        &store_params_a,
    )
    .await
    .unwrap();
    let dataset_a = dataset.with_storage(store_a.clone(), Some(store_params_a));

    let store_params_b = StorageParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([(
                "credential_generation".to_owned(),
                "secret-generation-b".to_owned(),
            )]),
        ))),
        ..Default::default()
    };
    let (store_b, _) = Storage::from_uri_and_params(
        dataset.session().store_registry(),
        dataset.uri(),
        &store_params_b,
    )
    .await
    .unwrap();
    assert!(!Arc::ptr_eq(&store_a, &store_b));
    let dataset_b = dataset.with_storage(store_b.clone(), Some(store_params_b));

    let _ = store_a.io_stats_incremental();
    let _ = store_b.io_stats_incremental();

    dataset_a
        .scan()
        .nearest("vector", &query, 20)
        .unwrap()
        .minimum_nprobes(4)
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();

    let frag_reuse_uuid = dataset_a.frag_reuse_index_uuid().await;
    let index_path = dataset_a
        .indice_files_dir(&index_meta)
        .unwrap()
        .join(index_meta.uuid.to_string())
        .join(INDEX_FILE_NAME);
    let state_cache_key =
        IvfIndexStateCacheKey::new(&index_meta.uuid, &store_a.store_prefix, index_path.as_ref());
    let cached_state = if matches!(index_version, IndexFileVersion::V3) {
        Some(
            dataset_a
                .index_cache
                .get_with_key(&state_cache_key)
                .await
                .expect("V3 IVF state should be cached"),
        )
    } else {
        None
    };
    let index_path_fragment = format!("_indices/{}", index_meta.uuid);
    let first_store_stats = store_a.io_stats_incremental();
    assert!(
        first_store_stats
            .requests
            .iter()
            .any(|request| request.path.as_ref().contains(&index_path_fragment)),
        "the first query should read the index through the first object store: {first_store_stats:#?}"
    );
    let partition_keys = ivf_partition_cache_keys(
        dataset.uri(),
        &index_meta.uuid,
        frag_reuse_uuid.as_ref(),
        4,
        &index_version,
    );
    cache_backend.set_partition_keys(partition_keys.clone());
    for partition_key in &partition_keys {
        assert!(
            cache_backend.contains(partition_key).await,
            "the first query should populate portable partition entries"
        );
    }
    let index_entries_after_a = dataset.session().index_cache_stats().await.num_entries;
    let metadata_entries_after_a = dataset.session().metadata_cache_stats().await.num_entries;
    let _ = store_b.io_stats_incremental();

    cache_backend.set_bypass_partitions(true);
    let results = dataset_b
        .scan()
        .nearest("vector", &query, 20)
        .unwrap()
        .minimum_nprobes(4)
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let row_ids = results[ROW_ID]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .collect::<HashSet<_>>();
    let recall = row_ids.intersection(&ground_truth).count() as f32 / 20.0;
    assert_ge!(recall, 0.5);

    let old_store_stats = store_a.io_stats_incremental();
    let old_store_index_reads = old_store_stats
        .requests
        .iter()
        .filter(|request| request.path.as_ref().contains(&index_path_fragment))
        .count();
    let new_store_stats = store_b.io_stats_incremental();
    let new_store_index_reads = new_store_stats
        .requests
        .iter()
        .filter(|request| request.path.as_ref().contains(&index_path_fragment))
        .count();
    if matches!(index_version, IndexFileVersion::V3) {
        assert_eq!(
            old_store_index_reads, 0,
            "the new dataset query must not use readers bound to the old object store: {old_store_stats:#?}"
        );
        assert!(
            new_store_index_reads > 0,
            "the new dataset query should read the index through the new object store: {new_store_stats:#?}"
        );
    } else {
        // Legacy live indices are shared across dataset opens: their
        // readers stay bound to the object store that first populated the
        // cache, so the second dataset keeps reading through the old store.
        assert!(
            old_store_index_reads > 0,
            "the cached legacy index should keep reading through the original object store: {old_store_stats:#?}"
        );
        assert_eq!(
            new_store_index_reads, 0,
            "the cached legacy index must not reopen through the new object store: {new_store_stats:#?}"
        );
    }
    if let Some(cached_state) = cached_state {
        let state_after_rotation = dataset_b
            .index_cache
            .get_with_key(&state_cache_key)
            .await
            .expect("V3 IVF state should remain cached after rotation");
        assert!(
            Arc::ptr_eq(&cached_state, &state_after_rotation),
            "store-free IVF state should be reused across object-store generations"
        );
    }

    // Re-query through the first dataset: V3 portable state is rebound to
    // the store supplied by each reconstruction, while the cached legacy
    // index keeps reading through its original store. Either way the second
    // store must not be touched.
    let _ = store_a.io_stats_incremental();
    let _ = store_b.io_stats_incremental();
    dataset_a
        .scan()
        .nearest("vector", &query, 20)
        .unwrap()
        .minimum_nprobes(4)
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let store_a_stats = store_a.io_stats_incremental();
    let store_a_index_reads = store_a_stats
        .requests
        .iter()
        .filter(|request| request.path.as_ref().contains(&index_path_fragment))
        .count();
    let store_b_stats = store_b.io_stats_incremental();
    let store_b_index_reads = store_b_stats
        .requests
        .iter()
        .filter(|request| request.path.as_ref().contains(&index_path_fragment))
        .count();
    assert!(
        store_a_index_reads > 0,
        "re-querying the first dataset should read the index through its object store: {store_a_stats:#?}"
    );
    assert_eq!(
        store_b_index_reads, 0,
        "re-querying the first dataset must not use the second object store: {store_b_stats:#?}"
    );

    // Cache keys are opaque digests, so they cannot embed credential
    // material by construction. What rotation must not do is mint new
    // entries: the same portable state, partitions, and file metadata
    // serve both object-store generations.
    let index_entries_after_rotation = dataset.session().index_cache_stats().await.num_entries;
    let metadata_entries_after_rotation =
        dataset.session().metadata_cache_stats().await.num_entries;
    assert_eq!(
        index_entries_after_rotation, index_entries_after_a,
        "credential rotation must not create new index cache entries"
    );
    assert_eq!(
        metadata_entries_after_rotation, metadata_entries_after_a,
        "credential rotation must not create new metadata cache entries"
    );

    cache_backend.set_bypass_partitions(false);
    let partition_hits_before = cache_backend.partition_hits();
    dataset_b
        .scan()
        .nearest("vector", &query, 20)
        .unwrap()
        .minimum_nprobes(4)
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    assert!(
        cache_backend.partition_hits() > partition_hits_before,
        "the second store should reuse portable partitions populated by the first"
    );
}

mod multi_column_planner {
    use std::any::Any;

    use arrow::datatypes::UInt64Type;
    use arrow_array::cast::AsArray;
    use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use datafusion::execution::SendableRecordBatchStream;
    use datafusion::logical_expr::{Expr, utils::conjunction};
    use lance_core::cache::LanceCache;
    use lance_core::deepsize::{Context, DeepSizeOf};
    use lance_core::utils::row_addr_remap::RowAddrRemap;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datafusion::planner::Planner;
    use lance_index::IndexType;
    use lance_index::scalar::expression::{
        ScalarIndexExpr, ScalarIndexLoader, ScalarIndexPlan, ScalarIndexSearch, ScalarQueryParser,
        create_filter_plan,
    };
    use lance_index::scalar::{
        AnyQuery, BuiltinIndexType, CreatedIndex, IndexStore, RowIdRemapper, ScalarIndexParams,
        SearchResult, UpdateCriteria,
    };
    use lance_select::RowAddrTreeMap;
    use rstest::rstest;

    use super::super::*;
    use crate::dataset::WriteParams;
    use crate::dataset::transaction::{Operation, Transaction};

    const PAIR_DETAILS_URL: &str = "/lance.test.PairIndexDetails";

    /// Has no index files: `load_index` panics, and [`PairLoader`] answers
    /// `ab_idx` searches by scanning the dataset.
    #[derive(Debug)]
    struct PairPlugin;

    #[async_trait]
    impl ScalarIndexPlugin for PairPlugin {
        fn name(&self) -> &str {
            "Pair"
        }

        fn provides_exact_answer(&self) -> bool {
            true
        }

        fn current_minor_version(
            &self,
            _index_version: u32,
            _index_details: &prost_types::Any,
        ) -> Option<u32> {
            Some(0)
        }

        fn version(&self) -> u32 {
            0
        }

        fn new_query_parser(
            &self,
            _index_name: String,
            _index_details: &prost_types::Any,
        ) -> Option<Box<dyn ScalarQueryParser>> {
            None
        }

        fn new_planner(
            &self,
            index_name: String,
            _index_details: &prost_types::Any,
            keys: &Fields,
        ) -> Option<Box<dyn ScalarIndexPlanner>> {
            Some(Box::new(PairPlanner {
                index_name,
                keys: keys.clone(),
            }))
        }

        async fn load_index(
            &self,
            _index_store: Arc<dyn IndexStore>,
            _index_details: &prost_types::Any,
            _index_version: u32,
            _frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
            _cache: &LanceCache,
        ) -> Result<Arc<dyn ScalarIndex>> {
            unimplemented!("PairLoader opens pair indices")
        }
    }

    /// Consumes every conjunct that reads only its key columns.
    #[derive(Debug)]
    struct PairPlanner {
        index_name: String,
        keys: Fields,
    }

    impl ScalarIndexPlanner for PairPlanner {
        fn plan<'a>(&self, conjuncts: &'a [Expr]) -> Option<ScalarIndexPlan<'a>> {
            let consumed = conjuncts
                .iter()
                .filter(|conjunct| {
                    let columns = conjunct.column_refs();
                    !columns.is_empty()
                        && columns
                            .iter()
                            .all(|column| self.keys.find(&column.name).is_some())
                })
                .collect::<Vec<_>>();
            let filter = conjunction(consumed.iter().map(|conjunct| (*conjunct).clone()))?;
            Some(ScalarIndexPlan {
                search: ScalarIndexSearch {
                    column: self.keys[0].name().clone(),
                    index_name: self.index_name.clone(),
                    index_type: "Pair".to_string(),
                    query: Arc::new(PairQuery(filter)),
                    needs_recheck: false,
                    fragment_bitmap: None,
                },
                consumed,
            })
        }
    }

    #[derive(Debug, PartialEq)]
    struct PairQuery(Expr);

    impl AnyQuery for PairQuery {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn format(&self, _col: &str) -> String {
            self.0.to_string()
        }

        fn to_expr(&self, _col: String) -> Expr {
            self.0.clone()
        }

        fn dyn_eq(&self, other: &dyn AnyQuery) -> bool {
            other.as_any().downcast_ref::<Self>() == Some(self)
        }
    }

    #[derive(Debug)]
    struct PairIndex(Dataset);

    impl DeepSizeOf for PairIndex {
        fn deep_size_of_children(&self, _context: &mut Context) -> usize {
            0
        }
    }

    #[async_trait]
    impl Index for PairIndex {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
            self
        }
        fn statistics(&self) -> Result<serde_json::Value> {
            Ok(serde_json::Value::Null)
        }
        async fn prewarm(&self) -> Result<()> {
            Ok(())
        }
        fn index_type(&self) -> IndexType {
            IndexType::Scalar
        }
        async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
            unimplemented!()
        }
    }

    #[async_trait]
    impl ScalarIndex for PairIndex {
        async fn search(
            &self,
            query: &dyn AnyQuery,
            _metrics: &dyn MetricsCollector,
        ) -> Result<SearchResult> {
            let query = query.as_any().downcast_ref::<PairQuery>().unwrap();
            Ok(SearchResult::exact(
                row_addrs(&self.0, query.0.clone()).await,
            ))
        }
        fn can_remap(&self) -> bool {
            false
        }
        async fn remap(&self, _: &RowAddrRemap, _: &dyn IndexStore) -> Result<CreatedIndex> {
            unimplemented!()
        }
        async fn update(
            &self,
            _: SendableRecordBatchStream,
            _: &dyn IndexStore,
            _: Option<lance_index::scalar::OldIndexDataFilter>,
        ) -> Result<CreatedIndex> {
            unimplemented!()
        }
        fn update_criteria(&self) -> UpdateCriteria {
            unimplemented!()
        }
        fn derive_index_params(&self) -> Result<ScalarIndexParams> {
            unimplemented!()
        }
    }

    struct PairLoader<'a>(&'a Dataset);

    #[async_trait]
    impl ScalarIndexLoader for PairLoader<'_> {
        async fn load_index(
            &self,
            column: &str,
            index_name: &str,
            metrics: &dyn MetricsCollector,
        ) -> Result<Arc<dyn ScalarIndex>> {
            if index_name == "ab_idx" {
                return Ok(Arc::new(PairIndex(self.0.clone())));
            }
            ScalarIndexLoader::load_index(self.0, column, index_name, metrics).await
        }
    }

    async fn row_addrs(dataset: &Dataset, filter: Expr) -> RowAddrTreeMap {
        let batch = dataset
            .scan()
            .filter_expr(filter)
            .with_row_address()
            .use_scalar_index(false)
            .try_into_batch()
            .await
            .unwrap();
        let addrs = batch.column_by_name("_rowaddr").unwrap();
        RowAddrTreeMap::from_iter(addrs.as_primitive::<UInt64Type>().values().iter().copied())
    }

    fn sorted(rows: &RowAddrTreeMap) -> Vec<u64> {
        rows.row_addrs().unwrap().map(u64::from).collect()
    }

    async fn pair_dataset(uri: &str) -> Dataset {
        let schema = Arc::new(ArrowSchema::new(
            ["a", "b", "c", "d"]
                .map(|name| Field::new(name, DataType::Int32, false))
                .to_vec(),
        ));
        let column = |modulus: i32| -> ArrayRef {
            Arc::new(Int32Array::from_iter_values(
                (0..600).map(|row| row % modulus),
            ))
        };
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![column(4), column(11), column(5), column(13)],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            uri,
            Some(WriteParams {
                max_rows_per_file: 200,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);
        dataset
            .create_index(
                &["c"],
                IndexType::BTree,
                Some("c_idx".to_string()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                false,
            )
            .await
            .unwrap();

        let mut ab_idx = dataset.load_indices().await.unwrap()[0].clone();
        ab_idx.uuid = Uuid::new_v4();
        ab_idx.name = "ab_idx".to_string();
        ab_idx.fields = vec![
            dataset.schema().field("a").unwrap().id,
            dataset.schema().field("b").unwrap().id,
        ];
        ab_idx.index_details = Some(Arc::new(prost_types::Any {
            type_url: PAIR_DETAILS_URL.to_string(),
            value: Vec::new(),
        }));
        ab_idx.files = None;
        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![ab_idx],
                removed_indices: vec![],
            },
            None,
        );
        dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
            .unwrap();
        dataset
    }

    fn search<'e>(expr: &'e ScalarIndexExpr, index_name: &str) -> Option<&'e ScalarIndexSearch> {
        match expr {
            ScalarIndexExpr::Query(search) => (search.index_name == index_name).then_some(search),
            ScalarIndexExpr::Not(inner) => search(inner, index_name),
            ScalarIndexExpr::And(lhs, rhs) | ScalarIndexExpr::Or(lhs, rhs) => {
                search(lhs, index_name).or_else(|| search(rhs, index_name))
            }
        }
    }

    #[rstest]
    #[case::with_column_index(
        "a = 1 AND b > 5 AND c = 3",
        "AND([a = Int32(1) AND b > Int32(5)]@ab_idx(Pair),[c = 3]@c_idx(BTree))",
        None
    )]
    #[case::with_row_residual(
        "a = 1 AND b > 5 AND d < 7",
        "[a = Int32(1) AND b > Int32(5)]@ab_idx(Pair)",
        Some("d < Int32(7)")
    )]
    #[tokio::test]
    async fn multi_column_planner_routes_and_matches_rows(
        #[case] filter: &str,
        #[case] index_query: &str,
        #[case] refine: Option<&str>,
    ) {
        let test_dir = TempStrDir::default();
        let dataset = pair_dataset(test_dir.as_str()).await;
        // `load_indices` hides indices whose plugin this build lacks.
        let indices = load_all_indices(&dataset).await.unwrap();
        let info = dataset
            .scalar_index_info_with_plugins(&indices, &HashSet::new(), |details: &IndexDetails| {
                if details.0.type_url == PAIR_DETAILS_URL {
                    Ok(&PairPlugin as &dyn ScalarIndexPlugin)
                } else {
                    details.get_plugin()
                }
            })
            .await
            .unwrap();

        let planner = Planner::new(Arc::new(ArrowSchema::from(dataset.schema())));
        let parsed = planner.parse_filter(filter).unwrap();
        let plan = create_filter_plan(planner.optimize_expr(parsed.clone()).unwrap(), &info, true)
            .unwrap();
        let index_expr = plan.index_query.as_ref().unwrap();
        assert_eq!(index_expr.to_string(), index_query);
        assert_eq!(
            plan.refine_expr
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            refine
        );
        let all_fragments = RoaringBitmap::from_iter(0..3);
        assert_eq!(
            search(index_expr, "ab_idx").unwrap().fragment_bitmap,
            Some(all_fragments)
        );

        let result = index_expr
            .evaluate(&PairLoader(&dataset), &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(result.is_exact());
        let mut rows = result.lower.allow_list().unwrap().clone();
        if let Some(refine) = plan.refine_expr {
            rows &= row_addrs(&dataset, refine).await;
        }
        let expected = row_addrs(&dataset, parsed).await;
        assert!(!sorted(&expected).is_empty());
        assert_eq!(sorted(&rows), sorted(&expected));
    }

    #[tokio::test]
    async fn ignored_multi_column_index_leaves_its_conjuncts_to_refine() {
        let test_dir = TempStrDir::default();
        let dataset = pair_dataset(test_dir.as_str()).await;
        let indices = load_all_indices(&dataset).await.unwrap();
        let ignored = HashSet::from(["ab_idx".to_string()]);
        let info = dataset
            .scalar_index_info_with_plugins(&indices, &ignored, |details: &IndexDetails| {
                if details.0.type_url == PAIR_DETAILS_URL {
                    Ok(&PairPlugin as &dyn ScalarIndexPlugin)
                } else {
                    details.get_plugin()
                }
            })
            .await
            .unwrap();

        let planner = Planner::new(Arc::new(ArrowSchema::from(dataset.schema())));
        let filter = planner.parse_filter("a = 1 AND b > 5 AND c = 3").unwrap();
        let plan = create_filter_plan(planner.optimize_expr(filter).unwrap(), &info, true).unwrap();
        assert_eq!(
            plan.index_query
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("[c = 3]@c_idx(BTree)")
        );
        assert_eq!(
            plan.refine_expr
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("a = Int32(1) AND b > Int32(5)")
        );
    }
}

#[test]
fn portable_state_key_preserves_physical_and_dataset_isolation() {
    let uuid = Uuid::from_u128(1);
    let other_uuid = Uuid::from_u128(2);
    let digest = |dataset: &str, key: &IvfIndexStateCacheKey<'_>| {
        let mut builder = KeyBuilder::new(
            CacheNamespace::root().child(dataset),
            IvfIndexStateCacheKey::stable_type_id(),
            IvfIndexStateCacheKey::schema(),
        );
        key.write_key(&mut builder);
        builder.finish()
    };
    let key = IvfIndexStateCacheKey::new(&uuid, "s3$bucket", "ds/_indices/1/index.idx");
    let original = digest("dataset", &key);
    assert_ne!(original, digest("clone", &key));
    for candidate in [
        IvfIndexStateCacheKey::new(&other_uuid, key.store, key.path),
        IvfIndexStateCacheKey::new(&uuid, "s3$other-bucket", key.path),
        IvfIndexStateCacheKey::new(&uuid, key.store, "elsewhere/_indices/1/index.idx"),
    ] {
        assert_ne!(original, digest("dataset", &candidate));
    }
    // A v1 key does not describe the physical store. Neither a plain nor a
    // remapped v1 entry can be safely reinterpreted as the new identity.
    for fri in [None, Some(&other_uuid)] {
        let mut old = KeyBuilder::new(
            CacheNamespace::root().child("dataset"),
            "IvfIndexState",
            CacheKeySchema::new("lance.index.ivf-state-key", 1),
        );
        write_index_identity(&mut old, &uuid, fri);
        assert_ne!(original, old.finish());
        let legacy = LegacyVectorIndexCacheKey::new(&uuid, fri);
        let mut builder = KeyBuilder::new(
            CacheNamespace::root().child("dataset"),
            LegacyVectorIndexCacheKey::stable_type_id(),
            LegacyVectorIndexCacheKey::schema(),
        );
        legacy.write_key(&mut builder);
        assert_ne!(original, builder.finish());
    }
    assert_eq!(LegacyVectorIndexCacheKey::schema().version(), 1);
}

/// An old-key entry may be from another store binding at the same dataset URI.
/// Keep its bytes untouched, but never promote it into the physical-file key.
#[tokio::test]
async fn portable_state_schema_change_does_not_promote_unqualified_state() {
    #[derive(Debug)]
    struct OldStateKey<'a>(&'a Uuid);
    impl CacheKey for OldStateKey<'_> {
        type ValueType = IvfStateEntryBox;
        fn key(&self) -> std::borrow::Cow<'_, str> {
            self.0.to_string().into()
        }
        fn type_name() -> &'static str {
            "IvfIndexState"
        }
        fn schema() -> CacheKeySchema {
            CacheKeySchema::new("lance.index.ivf-state-key", 1)
        }
        fn write_key(&self, builder: &mut KeyBuilder) {
            write_index_identity(builder, self.0, None);
        }
        fn codec() -> Option<lance_core::cache::CacheCodec> {
            IvfIndexStateCacheKey::codec()
        }
    }
    let mut dataset = gen_batch()
        .col("vector", array::rand_vec::<Float32Type>(4.into()))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(8))
        .await
        .unwrap();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".into()),
            &VectorIndexParams::ivf_flat(1, DistanceType::L2),
            true,
        )
        .await
        .unwrap();
    let meta = dataset
        .load_indices_by_name("vector_idx")
        .await
        .unwrap()
        .pop()
        .unwrap();
    let store = dataset.storage_for_index(&meta).await.unwrap();
    let path = dataset
        .indice_files_dir(&meta)
        .unwrap()
        .join(meta.uuid.to_string())
        .join(INDEX_FILE_NAME);
    let key = IvfIndexStateCacheKey::new(&meta.uuid, &store.store_prefix, path.as_ref());
    dataset
        .open_vector_index("vector", &meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let state = dataset.index_cache.get_with_key(&key).await.unwrap();
    let backend = Arc::new(SerializingCacheBackend::new());
    dataset.index_cache = crate::session::Session::with_index_cache_backend(
        backend.clone(),
        1024 * 1024,
        Arc::default(),
    )
    .index_cache
    .for_dataset(dataset.uri())
    .into();
    let old_key = OldStateKey(&meta.uuid);
    dataset.index_cache.insert_with_key(&old_key, state).await;
    assert!(dataset.index_cache.get_with_key(&key).await.is_none());
    let metrics = lance_index::metrics::LocalMetricsCollector::default();
    dataset
        .open_vector_index("vector", &meta.uuid, &metrics)
        .await
        .unwrap();
    assert_eq!(
        metrics
            .index_loads
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );
    assert!(dataset.index_cache.get_with_key(&key).await.is_some());
    assert!(
        dataset.index_cache.get_with_key(&old_key).await.is_some(),
        "old bytes were not reinterpreted or removed"
    );
    let metrics = lance_index::metrics::LocalMetricsCollector::default();
    dataset
        .open_vector_index("vector", &meta.uuid, &metrics)
        .await
        .unwrap();
    assert_eq!(
        metrics
            .index_loads
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
}

#[tokio::test]
async fn live_query_index_handle_drops_on_cache_eviction_and_manifest_refresh() {
    let mut dataset = gen_batch()
        .col("vector", array::rand_vec::<Float32Type>(4.into()))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(8))
        .await
        .unwrap();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".into()),
            &VectorIndexParams::ivf_flat(1, DistanceType::L2),
            true,
        )
        .await
        .unwrap();
    let meta1 = dataset
        .load_indices_by_name("vector_idx")
        .await
        .unwrap()
        .pop()
        .unwrap();

    // Repeated query opens reuse the same live handle.
    let h1 = dataset
        .open_vector_index_for_query("vector", &meta1.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let h1_again = dataset
        .open_vector_index_for_query("vector", &meta1.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&h1, &h1_again));
    let weak_h1 = Arc::downgrade(&h1);
    drop(h1_again);
    drop(h1);
    // Still alive while IvfStateEntryBox remains cached.
    assert!(weak_h1.upgrade().is_some());

    // Evicting the index cache drops the live handle immediately even without
    // another lookup of `meta1.uuid`.
    dataset.index_cache.clear().await;
    assert!(
        weak_h1.upgrade().is_none(),
        "live handle must not outlive index cache eviction"
    );

    // Reopen, then rebuild the index with a new UUID and checkout_latest() on a
    // second reader handle; the reader's per-snapshot cache resets cleanly.
    let mut reader = dataset.clone();
    let r1 = reader
        .open_vector_index_for_query("vector", &meta1.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let weak_r1 = Arc::downgrade(&r1);
    drop(r1);
    assert!(weak_r1.upgrade().is_some());

    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".into()),
            &VectorIndexParams::ivf_flat(1, DistanceType::L2),
            true,
        )
        .await
        .unwrap();
    reader.checkout_latest().await.unwrap();
    assert!(
        reader
            .opened_vector_indices
            .read()
            .unwrap()
            .by_key
            .is_empty(),
        "checkout_latest must reset per-snapshot opened_vector_indices"
    );
    reader.index_cache.clear().await;
    assert!(
        weak_r1.upgrade().is_none(),
        "old index handle must drop after manifest refresh and cache eviction"
    );
}

#[tokio::test]
async fn ivf_rq_live_handle_drops_when_only_resident_entry_is_evicted() {
    use lance_index::vector::bq::RQBuildParams;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::storage::{ResidentColumnsKey, resident_store_is_live};

    let mut dataset = gen_batch()
        .col("vector", array::rand_vec::<Float32Type>(32.into()))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(64))
        .await
        .unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(4),
        RQBuildParams::new(5),
    );
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("rq_idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();
    let meta = dataset
        .load_indices_by_name("rq_idx")
        .await
        .unwrap()
        .pop()
        .unwrap();

    // Give `dataset.index_cache` its own cache instance so clearing
    // `dataset.session.index_cache` evicts ONLY `ResidentColumnsEntry` while
    // leaving `IvfStateEntryBox` intact and strongly cached.
    dataset.index_cache = Arc::new(
        crate::session::Session::new(1024 * 1024, 1024 * 1024, Arc::default())
            .index_cache
            .for_dataset(dataset.uri()),
    );

    let h1 = dataset
        .open_vector_index_for_query("vector", &meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let h2 = dataset
        .open_vector_index_for_query("vector", &meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&h1, &h2));

    let storage = dataset.storage_for_index(&meta).await.unwrap();
    let index_dir = dataset.indice_files_dir(&meta).unwrap();
    let aux_key = aux_file_key(&storage, &index_dir, &meta.uuid);
    let file_cache = dataset.session.index_cache.with_key_prefix("ivf-file");
    let res_key = ResidentColumnsKey::new(&aux_key);
    assert!(
        file_cache.get_with_key(&res_key).await.is_some(),
        "expected IVF_RQ resident columns entry in file cache"
    );

    let index_file = index_dir.join(meta.uuid.to_string()).join(INDEX_FILE_NAME);
    let state_key =
        IvfIndexStateCacheKey::new(&meta.uuid, &storage.store_prefix, index_file.as_ref());
    assert!(
        dataset.index_cache.get_with_key(&state_key).await.is_some(),
        "expected IvfStateEntryBox in dataset.index_cache"
    );

    let weak_h1 = Arc::downgrade(&h1);
    drop(h2);
    drop(h1);
    assert!(weak_h1.upgrade().is_some());
    assert!(resident_store_is_live(&aux_key));

    // Evict ONLY `ResidentColumnsEntry` (by clearing `session.index_cache`)
    // while `IvfStateEntryBox` remains strongly cached in `dataset.index_cache`.
    dataset.session.index_cache.clear().await;
    assert!(
        dataset.index_cache.get_with_key(&state_key).await.is_some(),
        "IvfStateEntryBox must still be cached"
    );
    assert!(
        weak_h1.upgrade().is_none(),
        "IVF_RQ live handle must drop immediately when ResidentColumnsEntry is evicted"
    );
    assert!(
        !resident_store_is_live(&aux_key),
        "IVF_RQ resident column store must be freed when ResidentColumnsEntry is evicted"
    );

    // Reverse eviction order: reopen so BOTH entries are cached again, then
    // evict ONLY `IvfStateEntryBox` (leaving `ResidentColumnsEntry` cached).
    // The drop hook on `IvfStateEntryBox` must unpin and drop the live handle
    // immediately so IVF centroids / `rq_search_cache` do not outlive eviction.
    let h3 = dataset
        .open_vector_index_for_query("vector", &meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(file_cache.get_with_key(&res_key).await.is_some());
    assert!(dataset.index_cache.get_with_key(&state_key).await.is_some());
    let weak_h3 = Arc::downgrade(&h3);
    drop(h3);
    assert!(weak_h3.upgrade().is_some());

    dataset.index_cache.clear().await;
    assert!(
        file_cache.get_with_key(&res_key).await.is_some(),
        "ResidentColumnsEntry must still be cached"
    );
    assert!(
        weak_h3.upgrade().is_none(),
        "IVF_RQ live handle must drop immediately when IvfStateEntryBox is evicted first"
    );
}

#[tokio::test]
async fn test_opt_c_persists_metadata_size_cold_open_io_and_clears_retained_buffers() {
    use crate::dataset::builder::DatasetBuilder;
    use crate::index::vector::ivf::v2::{FileMetadataCacheKey, IVFIndex};
    use crate::session::Session;
    use lance_index::vector::bq::RQBuildParams;
    use lance_index::vector::bq::builder::RabitQuantizer;
    use lance_index::vector::flat::index::FlatIndex;
    use lance_io::storage::StorageRegistry;
    use std::num::NonZero;

    let tmp_dir = TempStrDir::default();
    let uri = tmp_dir.as_str();
    let mut dataset = gen_batch()
        .col("vector", array::rand_vec::<Float32Type>(64.into()))
        .into_dataset(uri, FragmentCount::from(2), FragmentRowCount::from(128))
        .await
        .unwrap();

    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::Cosine,
        IvfBuildParams::new(8),
        RQBuildParams::new(5),
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let version = dataset.manifest.version;

    // 1. Persisted `file_metadata_size_bytes` must be present on both index.idx and auxiliary.idx.
    let indices = dataset.load_indices().await.unwrap();
    let meta = indices.iter().find(|i| i.name == "vector_idx").unwrap();
    let meta_sizes = meta.file_metadata_size_map();
    let file_sizes = meta.file_size_map();
    assert!(
        meta_sizes.contains_key(INDEX_FILE_NAME),
        "index.idx must persist file_metadata_size_bytes"
    );
    assert!(
        meta_sizes.contains_key(INDEX_AUXILIARY_FILE_NAME),
        "auxiliary.idx must persist file_metadata_size_bytes"
    );
    assert!(meta_sizes[INDEX_FILE_NAME] <= file_sizes[INDEX_FILE_NAME]);
    assert!(meta_sizes[INDEX_AUXILIARY_FILE_NAME] <= file_sizes[INDEX_AUXILIARY_FILE_NAME]);

    // 2. Strict-cold (cache=0) explicit open + index listing + vector index open I/O check.
    let zero_session = Arc::new(Session::new(0, 0, Arc::new(StorageRegistry::default())));
    let cold_ds = DatasetBuilder::from_uri(uri)
        .with_version(version)
        .with_session(zero_session)
        .load()
        .await
        .unwrap();
    // Reset stats after open; load_indices() must do 0 storage reads on cache=0.
    cold_ds.table_state.storage.io_stats_incremental();
    let cold_indices = cold_ds.load_indices().await.unwrap();
    let plan_stats = cold_ds.table_state.storage.io_stats_incremental();
    assert_eq!(
        plan_stats.read_iops, 0,
        "Opt B should serve load_indices with 0 IOPS on cache=0"
    );

    let cold_meta = cold_indices
        .iter()
        .find(|i| i.name == "vector_idx")
        .unwrap();
    let opened = cold_ds
        .open_vector_index_for_query("vector", &cold_meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let open_stats = cold_ds.table_state.storage.io_stats_incremental();
    // On this small index (<=16 MiB index.idx, <=512 KiB auxiliary.idx), cold open
    // reads index.idx once and auxiliary.idx once (plus at most resident store if enabled).
    assert!(
        open_stats.read_iops <= 4,
        "expected minimal cold open IOPS, got {}",
        open_stats.read_iops
    );
    let ivf = opened
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .expect("expected IVF_RQ index");
    assert_eq!(
        ivf.index_reader_retained_global_buffers_len(),
        0,
        "live index_reader must have empty retained_global_buffers after open"
    );
    assert_eq!(
        ivf.storage_reader_retained_global_buffers_len(),
        0,
        "live storage_reader must have empty retained_global_buffers after open"
    );
    assert!(
        !ivf.has_rq_search_cache(),
        "Cosine IVF_RQ must skip centroid rotation and have no RabitSearchCache"
    );

    // 3. Prod-cold (cache=64 MiB) + state-hit / metadata-miss `open_reader_cached` buffer release check.
    let prod_session = Arc::new(Session::new(
        64 << 20,
        64 << 20,
        Arc::new(StorageRegistry::default()),
    ));
    let prod_ds = DatasetBuilder::from_uri(uri)
        .with_version(version)
        .with_session(prod_session.clone())
        .load()
        .await
        .unwrap();
    let prod_meta = prod_ds
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|i| i.name == "vector_idx")
        .unwrap()
        .clone();
    let _first = prod_ds
        .open_vector_index_for_query("vector", &prod_meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();

    // Check cached FileMetadata in metadata_cache has empty retained_global_buffers.
    let idx_path = prod_ds
        .indice_files_dir(&prod_meta)
        .unwrap()
        .join(prod_meta.uuid.to_string())
        .join(INDEX_FILE_NAME);
    let aux_path = prod_ds
        .indice_files_dir(&prod_meta)
        .unwrap()
        .join(prod_meta.uuid.to_string())
        .join(INDEX_AUXILIARY_FILE_NAME);
    let cached_idx_meta = prod_ds
        .table_state
        .metadata_cache
        .with_key_prefix(idx_path.as_ref())
        .get_with_key(&FileMetadataCacheKey)
        .await
        .expect("index.idx metadata should be cached");
    assert!(cached_idx_meta.retained_global_buffers.is_empty());
    let cached_aux_meta = prod_ds
        .table_state
        .metadata_cache
        .with_key_prefix(aux_path.as_ref())
        .get_with_key(&FileMetadataCacheKey)
        .await
        .expect("auxiliary.idx metadata should be cached");
    assert!(cached_aux_meta.retained_global_buffers.is_empty());

    // Clear ONLY metadata_cache (forcing open_reader_cached miss during state-hit reconstruction).
    prod_session.metadata_cache().cache().clear().await;
    // Open via a fresh Dataset handle sharing the same index_cache so live handle cache misses
    // but IvfIndexState hits and runs `open_reader_cached`!
    let prod_ds2 = DatasetBuilder::from_uri(uri)
        .with_version(version)
        .with_session(prod_session)
        .load()
        .await
        .unwrap();
    let reconstructed = prod_ds2
        .open_vector_index_from_metadata("vector", &prod_meta, &NoOpMetricsCollector)
        .await
        .unwrap();
    let ivf_rec = reconstructed
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .unwrap();
    assert_eq!(ivf_rec.index_reader_retained_global_buffers_len(), 0);
    assert_eq!(ivf_rec.storage_reader_retained_global_buffers_len(), 0);
    let rec_idx_meta = prod_ds2
        .table_state
        .metadata_cache
        .with_key_prefix(idx_path.as_ref())
        .get_with_key(&FileMetadataCacheKey)
        .await
        .expect("reconstructed index.idx metadata should be cached");
    assert!(rec_idx_meta.retained_global_buffers.is_empty());
    let rec_aux_meta = prod_ds2
        .table_state
        .metadata_cache
        .with_key_prefix(aux_path.as_ref())
        .get_with_key(&FileMetadataCacheKey)
        .await
        .expect("reconstructed auxiliary.idx metadata should be cached");
    assert!(rec_aux_meta.retained_global_buffers.is_empty());

    // 4. Invalid oversize file_metadata_size_bytes (> file_size) must be ignored cleanly.
    let mut bad_hint_meta = cold_meta.clone();
    if let Some(files) = bad_hint_meta.files.as_mut() {
        for f in files {
            f.file_metadata_size_bytes = Some(NonZero::new(f.size_bytes + 1_000_000).unwrap());
        }
    }
    let opened_bad_hint = cold_ds
        .open_vector_index_from_metadata("vector", &bad_hint_meta, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        opened_bad_hint
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
            .is_some()
    );
}

#[tokio::test]
async fn test_opt_c3_dot_lazy_oncelock_and_cosine_l2_zero_rotation() {
    use crate::dataset::builder::DatasetBuilder;
    use crate::index::vector::ivf::v2::IVFIndex;
    use crate::session::{CacheSpec, Session};
    use arrow_array::Float32Array;
    use lance_core::deepsize::DeepSizeOf;
    use lance_index::vector::bq::RQBuildParams;
    use lance_index::vector::bq::builder::RabitQuantizer;
    use lance_index::vector::flat::index::FlatIndex;
    use lance_io::storage::StorageRegistry;

    for (metric, expect_cache) in [
        (DistanceType::Cosine, false),
        (DistanceType::L2, false),
        (DistanceType::Dot, true),
    ] {
        let tmp_dir = TempStrDir::default();
        let uri = tmp_dir.as_str();
        let mut dataset = gen_batch()
            .col("vector", array::rand_vec::<Float32Type>(64.into()))
            .into_dataset(uri, FragmentCount::from(2), FragmentRowCount::from(128))
            .await
            .unwrap();
        let params = VectorIndexParams::with_ivf_rq_params(
            metric,
            IvfBuildParams::new(8),
            RQBuildParams::new(5),
        );
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        // 1. In-memory session shares the live Arc<IVFIndex> handle between
        // open_vector_index_for_query and concurrent scan() calls, so we can
        // observe lazy per-partition OnceLock initialization directly.
        let mem_session = Arc::new(Session::new(
            64 << 20,
            64 << 20,
            Arc::new(StorageRegistry::default()),
        ));
        let mem_ds = DatasetBuilder::from_uri(uri)
            .with_session(mem_session)
            .load()
            .await
            .unwrap();
        let meta = mem_ds
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|i| i.name == "vector_idx")
            .unwrap()
            .clone();

        let opened = mem_ds
            .open_vector_index_for_query("vector", &meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ivf = opened
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
            .unwrap();
        assert_eq!(ivf.has_rq_search_cache(), expect_cache);
        assert_eq!(
            ivf.rq_search_cache_initialized_slots(),
            0,
            "no centroid rotations should run eagerly at open for {metric:?}"
        );

        let query = Arc::new(Float32Array::from(vec![0.25f32; 64]));
        let mut tasks = Vec::new();
        for _ in 0..4 {
            let ds_c = mem_ds.clone();
            let q = query.clone();
            tasks.push(tokio::spawn(async move {
                ds_c.scan()
                    .nearest("vector", q.as_ref(), 5)
                    .unwrap()
                    .nprobes(2)
                    .try_into_batch()
                    .await
                    .unwrap()
            }));
        }
        let mut first_batch = None;
        for t in tasks {
            let batch = t.await.unwrap();
            assert_eq!(batch.num_rows(), 5);
            if let Some(ref expected) = first_batch {
                assert_eq!(&batch, expected);
            } else {
                first_batch = Some(batch);
            }
        }

        if expect_cache {
            // Only the probed partitions were lazily rotated (<= 8, > 0).
            let initialized = ivf.rq_search_cache_initialized_slots();
            assert!(
                initialized > 0 && initialized <= 8,
                "expected lazy Dot rotation of probed partitions only, got {initialized}"
            );
        } else {
            assert_eq!(ivf.rq_search_cache_initialized_slots(), 0);
        }

        // 2. Disk-backed SerializingCacheBackend round-trips IvfStateEntryBox cleanly
        // and returns identical results across concurrent queries.
        let disk_backend = Arc::new(SerializingCacheBackend::new());
        let disk_session = Arc::new(Session::with_cache_backends(
            CacheSpec::Backend(disk_backend),
            CacheSpec::Default,
            Arc::new(StorageRegistry::default()),
        ));
        let disk_ds = DatasetBuilder::from_uri(uri)
            .with_session(disk_session)
            .load()
            .await
            .unwrap();
        let disk_batch = disk_ds
            .scan()
            .nearest("vector", query.as_ref(), 5)
            .unwrap()
            .nprobes(2)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(&disk_batch, first_batch.as_ref().unwrap());

        // Verify DeepSizeOf on IvfStateEntryBox is positive and deterministic.
        let state_entry = ivf.to_state_entry();
        assert!(state_entry.deep_size_of() > 0);
    }
}

#[tokio::test]
async fn test_opt_c_legacy_v0_11_v0_16_with_files_and_block_size_16_open_cleanly() {
    use crate::dataset::builder::DatasetBuilder;
    use lance_table::format::IndexFile;

    for (fixture, col, expect_pre_025_unsupported) in [
        ("v0.11.0/legacy_hnsw_sq", "vector", false),
        ("v0.16.1/legacy_ivf_hnsw_pq", "vector", true),
        (
            "v0.30.0_pre_created_at/index_without_created_at",
            "vec",
            false,
        ),
    ] {
        let test_dir = copy_test_data_to_tmp(fixture).unwrap();
        let ds = Dataset::open(&test_dir.path_str()).await.unwrap();
        let mut meta = ds.load_indices().await.unwrap().first().unwrap().clone();
        // Populate `files` sizes including `auxiliary.idx` to exercise parallel
        // `tokio::join!` where v2 `FileReader::try_open(auxiliary.idx)` fails with
        // VersionConflict and must be safely dropped on the V1 dispatch arm.
        let idx_dir = ds
            .indice_files_dir(&meta)
            .unwrap()
            .join(meta.uuid.to_string());
        let mut files = Vec::new();
        for name in [INDEX_FILE_NAME, INDEX_AUXILIARY_FILE_NAME] {
            let p = idx_dir.clone().join(name);
            if let Ok(stat) = ds.table_state.storage.stat(&p).await {
                files.push(IndexFile {
                    path: name.to_string(),
                    size_bytes: stat.size,
                    file_metadata_size_bytes: None,
                });
            }
        }
        meta.files = Some(files);
        let opened = ds
            .open_vector_index_from_metadata(col, &meta, &NoOpMetricsCollector)
            .await;
        if expect_pre_025_unsupported {
            assert!(
                matches!(opened, Err(crate::Error::NotSupported { .. })),
                "pre-0.25 fixture {fixture} must reach NotSupported (not VersionConflict), got {:?}",
                opened.err()
            );
        } else {
            assert!(
                opened.is_ok(),
                "legacy fixture {fixture} failed to open: {:?}",
                opened.err()
            );
        }

        // Also open with block_size = 16 (< FOOTER_LEN = 40) to verify footer-length clamping.
        let ds_small_block = DatasetBuilder::from_uri(test_dir.path_str())
            .with_block_size(16)
            .load()
            .await
            .unwrap();
        let opened_small = ds_small_block
            .open_vector_index_from_metadata(col, &meta, &NoOpMetricsCollector)
            .await;
        if expect_pre_025_unsupported {
            assert!(
                matches!(opened_small, Err(crate::Error::NotSupported { .. })),
                "pre-0.25 fixture {fixture} with block_size=16 must reach NotSupported, got {:?}",
                opened_small.err()
            );
        } else {
            assert!(
                opened_small.is_ok(),
                "legacy fixture {fixture} with block_size=16 failed: {:?}",
                opened_small.err()
            );
        }
    }
}

#[tokio::test]
async fn test_opt_b_named_branch_recreation_checks_branch_existence() {
    let test_dir = TempStrDir::default();
    let test_uri = test_dir.as_str();
    let (mut main_ds, _) = generate_test_dataset::<Float32Type>(test_uri, 0.0..1.0).await;
    let branch_ds = main_ds.create_branch("feature", 1u64, None).await.unwrap();
    let branch_uri = branch_ds.uri().to_string();

    let session = Arc::new(crate::session::Session::new(0, 0, Default::default()));
    let opened = crate::DatasetBuilder::from_uri(&branch_uri)
        .with_session(session)
        .load()
        .await
        .unwrap();

    // Delete and recreate branch "feature" -> incarnation changes.
    main_ds.delete_branch("feature").await.unwrap();
    let _recreated = main_ds.create_branch("feature", 1u64, None).await.unwrap();

    let err = opened.load_indices().await.unwrap_err();
    assert!(
        matches!(err, crate::Error::RefNotFound { .. }),
        "deleted+recreated branch must fail ensure_branch_exists, got {err:?}"
    );
}

#[rstest]
#[case::retained_cache_hit(true)]
#[case::listing_cache_hit(false)]
#[tokio::test]
async fn test_named_branch_recreation_rejects_warm_index_metadata_cache(
    #[case] keep_retained: bool,
) {
    let test_dir = TempStrDir::default();
    let mut main_ds = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_dataset(
            test_dir.as_str(),
            FragmentCount::from(1),
            FragmentRowCount::from(16),
        )
        .await
        .unwrap();
    main_ds
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let version = main_ds.version().version;
    let branch_ds = main_ds
        .create_branch("feature", version, None)
        .await
        .unwrap();
    let branch_uri = branch_ds.uri().to_string();

    let session = Arc::new(Session::default());
    let mut opened = DatasetBuilder::from_uri(&branch_uri)
        .with_session(session)
        .load()
        .await
        .unwrap();

    // Warm both the snapshot-retained listing and the shared index metadata cache.
    let warmed = opened
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap();
    assert!(warmed.iter().any(|idx| idx.name == "id_idx"));

    if !keep_retained {
        opened.table_state.clear_loaded_index_metadata();
    }

    // Delete and recreate branch "feature" -> incarnation changes.
    main_ds.delete_branch("feature").await.unwrap();
    let _recreated = main_ds
        .create_branch("feature", version, None)
        .await
        .unwrap();

    let err = opened
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap_err();
    assert!(
        matches!(err, crate::Error::RefNotFound { .. }),
        "deleted+recreated branch must fail ensure_branch_exists on warm cache, got {err:?}"
    );
    assert!(
        err.to_string().contains("branch feature"),
        "unexpected error message: {err}"
    );

    let err = opened
        .index_scan_statistics_many(
            &["id_idx".to_string()],
            IndexScanStatisticsOptions::default(),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, crate::Error::RefNotFound { .. }),
        "index_scan_statistics_many must fail ensure_branch_exists on warm cache, got {err:?}"
    );
}

#[tokio::test]
async fn test_opt_c2_merge_existing_index_segments_persists_both_metadata_size_hints() {
    use arrow_array::FixedSizeListArray;
    use lance_arrow::FixedSizeListArrayExt;

    let tmp_dir = TempStrDir::default();
    let uri = tmp_dir.as_str();
    let mut dataset = gen_batch()
        .col("vector", array::rand_vec::<Float32Type>(16.into()))
        .into_dataset(uri, FragmentCount::from(2), FragmentRowCount::from(64))
        .await
        .unwrap();

    let centroids = FixedSizeListArray::try_new_from_values(
        arrow_array::Float32Array::from(vec![0.0f32; 32]),
        16,
    )
    .unwrap();
    let params = VectorIndexParams::with_ivf_flat_params(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(2, Arc::new(centroids)).unwrap(),
    );
    let seg0 = dataset
        .create_index_builder(&["vector"], IndexType::Vector, &params)
        .name("vector_idx".to_string())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let seg1 = dataset
        .create_index_builder(&["vector"], IndexType::Vector, &params)
        .name("vector_idx".to_string())
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();

    let merged = dataset
        .merge_existing_index_segments(vec![seg0, seg1])
        .await
        .unwrap();
    let meta_sizes = merged.file_metadata_size_map();
    let file_sizes = merged.file_size_map();
    assert!(
        meta_sizes.contains_key(INDEX_FILE_NAME),
        "merged index.idx must persist file_metadata_size_bytes"
    );
    assert!(
        meta_sizes.contains_key(INDEX_AUXILIARY_FILE_NAME),
        "merged auxiliary.idx must persist file_metadata_size_bytes"
    );
    assert!(meta_sizes[INDEX_FILE_NAME] <= file_sizes[INDEX_FILE_NAME]);
    assert!(meta_sizes[INDEX_AUXILIARY_FILE_NAME] <= file_sizes[INDEX_AUXILIARY_FILE_NAME]);

    dataset
        .commit_existing_index_segments("vector_idx", "vector", vec![merged.clone()])
        .await
        .unwrap();
    let committed = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(committed.len(), 1);
    assert_eq!(committed[0].file_size_map(), merged.file_size_map());
    assert_eq!(
        committed[0].file_metadata_size_map(),
        merged.file_metadata_size_map()
    );
}

#[tokio::test]
async fn test_reconfigure_base_store_params_rebinds_live_vector_index() {
    let base_dir = TempStrDir::default();
    let target_dir = TempStrDir::default();
    let mut source = gen_batch()
        .col("vector", array::rand_vec::<Float32Type>(32.into()))
        .into_dataset(
            base_dir.as_str(),
            FragmentCount::from(2),
            FragmentRowCount::from(32),
        )
        .await
        .unwrap();
    source
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".into()),
            &VectorIndexParams::ivf_flat(2, DistanceType::L2),
            false,
        )
        .await
        .unwrap();
    let base_uri = source.uri().to_string();
    let cloned = source
        .shallow_clone(target_dir.as_str(), source.version().version, None)
        .await
        .unwrap();

    let tracker_a = Arc::new(IOTracker::default());
    let tracker_b = Arc::new(IOTracker::default());
    let params_with_wrapper = |tracker: &Arc<IOTracker>| StorageParams {
        backend_wrappers: vec![tracker.clone() as Arc<dyn BackendWrapper>],
        ..Default::default()
    };

    let original = cloned
        .reconfigure(DatasetRuntimeConfig {
            base_store_params: HashMap::from([(base_uri.clone(), params_with_wrapper(&tracker_a))]),
            ..Default::default()
        })
        .await
        .unwrap();
    let indices = original.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(indices.len(), 1);
    let meta = &indices[0];
    assert!(
        meta.base_id.is_some(),
        "shallow-cloned vector index must reference the source base"
    );

    // Open the vector index through tracker_a, populating opened_vector_indices.
    let h1 = original
        .open_vector_index_for_query("vector", &meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let _ = tracker_a.incremental_stats();
    let _ = tracker_b.incremental_stats();

    let reconfigured = original
        .reconfigure(DatasetRuntimeConfig {
            base_store_params: HashMap::from([(base_uri, params_with_wrapper(&tracker_b))]),
            ..Default::default()
        })
        .await
        .unwrap();

    let h2 = reconfigured
        .open_vector_index_for_query("vector", &meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        !Arc::ptr_eq(&h1, &h2),
        "reconfigure with updated base_store_params must not reuse live vector index bound to old base store"
    );

    // Verify reads through the reconfigured handle use tracker_b, not tracker_a.
    let query = arrow_array::Float32Array::from(vec![0.0f32; 32]);
    let _ = reconfigured
        .scan()
        .nearest("vector", &query, 5)
        .unwrap()
        .nprobes(2)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        tracker_a.incremental_stats().read_iops,
        0,
        "reconfigured handle must not read vector index through old base store wrapper"
    );
    assert!(
        tracker_b.incremental_stats().read_iops > 0,
        "reconfigured handle must read vector index through new base store wrapper"
    );
}
