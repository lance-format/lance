// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::support::*;
use super::*;
use crate::dataset::WriteDestination;
use crate::dataset::transaction::DataOverlayGroup;
use crate::index::IndexScanStatistics;
use crate::index::frag_reuse_reader::tests::{
    fixture, install, persist_fixture, prepare_partition,
};
use crate::index::vector::details::vector_index_details;
use chrono::DateTime;
use lance_core::utils::testing::{ProxyObjectStore, ProxyObjectStorePolicy};
use lance_core::{ROW_ADDR, utils::address::RowAddress};
use lance_file::version::LanceFileVersion;
use lance_index::INDEX_AUXILIARY_FILE_NAME;
use lance_index::pb::{JsonIndexDetails, JsonTargetDataType, VectorIndexDetails, VectorMetricType};
use lance_index::scalar::minhash_lsh::MinHashQuery;
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
use lance_table::format::pb::fragment_reuse_index_details::InlineContent;
use lance_table::format::{Fragment, IndexFile};
use prost::Message;
use serde_json::json;
use std::{num::NonZeroU64, sync::Mutex};

#[tokio::test]
async fn test_bitmap_index_statistics_minimal_io_via_dataset() {
    const NUM_ROWS: usize = 500_000;
    let test_dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "status",
        DataType::Int32,
        false,
    )]));
    let values: Vec<i32> = (0..NUM_ROWS as i32).collect();
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(values))]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());

    let mut dataset = Dataset::write(reader, &test_dir, None).await.unwrap();
    let io_tracker = dataset
        .table_state
        .object_store
        .as_ref()
        .io_tracker()
        .clone();

    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
    dataset
        .create_index(
            &["status"],
            IndexType::Bitmap,
            Some("status_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();

    let indices = dataset.load_indices().await.unwrap();
    let index_meta = indices
        .iter()
        .find(|idx| idx.name == "status_idx")
        .expect("status_idx should exist");
    let lookup_path = dataset
        .indice_files_dir(index_meta)
        .unwrap()
        .join(index_meta.uuid.to_string())
        .join(BITMAP_LOOKUP_NAME);
    let meta = dataset
        .table_state
        .object_store
        .stat(&lookup_path)
        .await
        .unwrap();
    assert!(
        meta.size >= 1_000_000,
        "bitmap index should be large enough to fail without metadata path, size={} bytes",
        meta.size
    );

    // Reset stats collected during index creation
    io_tracker.incremental_stats();

    dataset.index_statistics("status_idx").await.unwrap();

    let stats = io_tracker.incremental_stats();
    assert_io_eq!(
        stats,
        read_bytes,
        4096,
        "index_statistics should only read the index footer; got {} bytes",
        stats.read_bytes
    );
    assert_io_lt!(
        stats,
        read_iops,
        3,
        "index_statistics should only require a head plus one range read; got {} ops",
        stats.read_iops
    );
    assert_io_eq!(
        stats,
        written_bytes,
        0,
        "index_statistics should not perform writes"
    );
}

/// Statistics for an index that is still a definition report no coverage.
///
/// The same shape the scalar side reports: the index is listed, indexed
/// rows are zero, and every row counts as unindexed.
#[tokio::test]
async fn test_statistics_for_a_definition_only_index() {
    let test_dir = tempfile::tempdir().unwrap();
    let rows = 100;
    let mut dataset = small_vector_dataset(test_dir.path(), rows).await;

    let params = VectorIndexParams::ivf_pq(10, 8, 4, DistanceType::L2, 1);
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, false)
        .await
        .unwrap();

    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("vector_idx").await.unwrap()).unwrap();
    assert_eq!(stats["num_indexed_rows"].as_u64(), Some(0));
    assert_eq!(stats["num_unindexed_rows"].as_u64(), Some(rows as u64));
    let scan = dataset
        .index_scan_statistics(
            "vector_idx",
            IndexScanStatisticsOptions::default().with_segment_stats(true),
        )
        .await
        .unwrap();
    assert!(scan.segments[0].ivf.is_none());
    assert_eq!(scan.coverage.unwrap().covered_fragment_live_rows, Some(0));
}

#[tokio::test]
async fn test_index_created_at_timestamp() {
    // Test that created_at is set when creating an index
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("values", DataType::Utf8, false),
    ]));

    let values = StringArray::from_iter_values(["hello", "world", "foo", "bar"]);
    let record_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..4)),
            Arc::new(values),
        ],
    )
    .unwrap();

    let reader = RecordBatchIterator::new(vec![record_batch].into_iter().map(Ok), schema.clone());

    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();

    // Record time before creating index
    let before_index = chrono::Utc::now();

    // Create a scalar index
    dataset
        .create_index(
            &["values"],
            IndexType::Scalar,
            Some("test_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    // Record time after creating index
    let after_index = chrono::Utc::now();

    // Get index metadata
    let indices = dataset.load_indices().await.unwrap();
    let test_index = indices.iter().find(|idx| idx.name == "test_idx").unwrap();

    // Verify created_at is set and within reasonable bounds
    assert!(test_index.created_at.is_some());
    let created_at = test_index.created_at.unwrap();
    assert!(created_at >= before_index);
    assert!(created_at <= after_index);
}

#[tokio::test]
async fn test_index_statistics_updated_at() {
    // Test that updated_at appears in index statistics
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("values", DataType::Utf8, false),
    ]));

    let values = StringArray::from_iter_values(["hello", "world", "foo", "bar"]);
    let record_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..4)),
            Arc::new(values),
        ],
    )
    .unwrap();

    let reader = RecordBatchIterator::new(vec![record_batch].into_iter().map(Ok), schema.clone());

    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();

    // Create a scalar index
    dataset
        .create_index(
            &["values"],
            IndexType::Scalar,
            Some("test_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    // Get index statistics
    let stats_str = dataset.index_statistics("test_idx").await.unwrap();
    let stats: serde_json::Value = serde_json::from_str(&stats_str).unwrap();

    // Verify updated_at_timestamp_ms field exists in statistics
    assert!(stats["updated_at_timestamp_ms"].is_number());
    let updated_at = stats["updated_at_timestamp_ms"].as_u64().unwrap();

    // Get the index metadata to compare with created_at
    let indices = dataset.load_indices().await.unwrap();
    let test_index = indices.iter().find(|idx| idx.name == "test_idx").unwrap();
    let created_at = test_index.created_at.unwrap().timestamp_millis() as u64;

    // For a single index, updated_at should equal created_at
    assert_eq!(updated_at, created_at);
}

#[tokio::test]
async fn test_index_statistics_updated_at_multiple_deltas() {
    // Test that updated_at reflects max(created_at) across multiple delta indices
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            false,
        ),
    ]));

    // Create initial dataset (need more rows for PQ training)
    let num_rows = 300;
    let float_arr = generate_random_array(4 * num_rows);
    let vectors = FixedSizeListArray::try_new_from_values(float_arr, 4).unwrap();
    let record_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..num_rows as i32)),
            Arc::new(vectors),
        ],
    )
    .unwrap();

    let reader = RecordBatchIterator::new(vec![record_batch].into_iter().map(Ok), schema.clone());

    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();

    // Create vector index
    let params = VectorIndexParams::ivf_pq(1, 8, 2, MetricType::L2, 2);
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("test_vec_idx".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();

    // Get initial statistics
    let stats_str_1 = dataset.index_statistics("test_vec_idx").await.unwrap();
    let stats_1: serde_json::Value = serde_json::from_str(&stats_str_1).unwrap();
    let initial_updated_at = stats_1["updated_at_timestamp_ms"].as_u64().unwrap();

    // Add more data to create additional delta indices
    std::thread::sleep(std::time::Duration::from_millis(10)); // Ensure different timestamp

    let num_rows_2 = 50;
    let float_arr_2 = generate_random_array(4 * num_rows_2);
    let vectors_2 = FixedSizeListArray::try_new_from_values(float_arr_2, 4).unwrap();
    let record_batch_2 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(
                num_rows as i32..(num_rows + num_rows_2) as i32,
            )),
            Arc::new(vectors_2),
        ],
    )
    .unwrap();

    let reader_2 =
        RecordBatchIterator::new(vec![record_batch_2].into_iter().map(Ok), schema.clone());

    dataset.append(reader_2, None).await.unwrap();

    // Update the index
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("test_vec_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();

    // Get updated statistics
    let stats_str_2 = dataset.index_statistics("test_vec_idx").await.unwrap();
    let stats_2: serde_json::Value = serde_json::from_str(&stats_str_2).unwrap();
    let final_updated_at = stats_2["updated_at_timestamp_ms"].as_u64().unwrap();

    // The updated_at should be newer than the initial one
    assert!(final_updated_at >= initial_updated_at);
}

#[tokio::test]
async fn test_index_statistics_updated_at_none_when_no_created_at() {
    // Test backward compatibility: when indices were created before the created_at field,
    // updated_at_timestamp_ms should be null

    // Use test data created with Lance 0.29.0 (before created_at field was added)
    let test_dir =
        copy_test_data_to_tmp("v0.30.0_pre_created_at/index_without_created_at").unwrap();
    let test_uri = test_dir.path_str();
    let test_uri = &test_uri;

    let dataset = Dataset::open(test_uri).await.unwrap();

    // Get the index metadata to verify created_at is None
    let indices = dataset.load_indices().await.unwrap();
    assert!(!indices.is_empty(), "Test dataset should have indices");

    // Verify that the index created with old version has no created_at
    for index in indices.iter() {
        assert!(
            index.created_at.is_none(),
            "Index from old version should have created_at = None"
        );
    }

    // Get index statistics - should work even with old indices
    let index_name = &indices[0].name;
    let stats_str = dataset.index_statistics(index_name).await.unwrap();
    let stats: serde_json::Value = serde_json::from_str(&stats_str).unwrap();

    // Verify updated_at_timestamp_ms field is null when no indices have created_at
    assert!(
        stats["updated_at_timestamp_ms"].is_null(),
        "updated_at_timestamp_ms should be null when no indices have created_at timestamps"
    );
}

#[tokio::test]
async fn test_describe_indices_tolerates_missing_index_details() {
    // An index whose manifest entry has no index details (e.g. created
    // before details were persisted) is still described on a best-effort
    // basis rather than causing describe_indices to error.
    use lance_datagen::{BatchCount, RowCount, array};

    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();
    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .into_reader_rows(RowCount::from(10), BatchCount::from(1));
    let dataset = Dataset::write(reader, test_uri, None).await.unwrap();
    let field_id = dataset.schema().field("id").unwrap().id;

    let metadata = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "mystery_idx".to_string(),
        fields: vec![field_id],
        covering_fields: vec![],
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(std::iter::once(0_u32).collect()),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };

    let desc = IndexDescriptionImpl::try_new(vec![metadata], &dataset)
        .await
        .unwrap();
    assert_eq!(desc.index_type(), "Unknown");
    assert_eq!(desc.type_url(), "");
    assert_eq!(desc.details().unwrap(), "{}");
    assert_eq!(desc.rows_indexed(), 10);
}

#[tokio::test]
async fn test_describe_indices_fragment_coverage_unions_segments() {
    let reader = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(8), BatchCount::from(1));
    let dataset = Dataset::write(
        reader,
        "memory://fragment-coverage-union",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 4);

    let field_id = dataset.schema().field("id").unwrap().id;
    let index_details =
        Arc::new(prost_types::Any::from_msg(&BTreeIndexDetails::default()).unwrap());
    let segment = |fragment_ids: &[u32]| IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "id_idx".to_string(),
        fields: vec![field_id],
        covering_fields: vec![],
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(fragment_ids.iter().copied().collect()),
        index_details: Some(index_details.clone()),
        index_version: IndexType::BTree.version(),
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };

    // Query-time fragment reuse can make two segment masks overlap. Union
    // them before comparing with the current dataset fragment ids.
    let first = segment(&[0, 1, 99]);
    let second = segment(&[1, 2]);
    let expected_bitmap_size = u64::try_from(first.fragment_bitmap_serialized_size().unwrap())
        .unwrap()
        + u64::try_from(second.fragment_bitmap_serialized_size().unwrap()).unwrap();
    let description = IndexDescriptionImpl::try_new(vec![first, second], &dataset)
        .await
        .unwrap();

    assert_eq!(
        description.fragment_coverage(),
        Some(&IndexFragmentCoverage {
            covered_fragment_count: 3,
            current_fragment_count: 4,
            missing_fragment_count: 1,
            stale_fragment_count: 1,
            fragment_bitmap_size_bytes: expected_bitmap_size,
        })
    );
}

#[tokio::test]
async fn test_describe_indices_derives_type_from_url_without_plugin() {
    // When index details exist but no plugin is registered for the type
    // URL, the index type is derived from the type URL rather than being
    // reported as the opaque "Unknown".
    use lance_datagen::{BatchCount, RowCount, array};

    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();
    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .into_reader_rows(RowCount::from(10), BatchCount::from(1));
    let dataset = Dataset::write(reader, test_uri, None).await.unwrap();
    let field_id = dataset.schema().field("id").unwrap().id;

    let metadata = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "mystery_idx".to_string(),
        fields: vec![field_id],
        covering_fields: vec![],
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(std::iter::once(0_u32).collect()),
        index_details: Some(Arc::new(prost_types::Any {
            type_url: "/lance.index.pb.MysteryIndexDetails".to_string(),
            value: Vec::new(),
        })),
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };

    let desc = IndexDescriptionImpl::try_new(vec![metadata], &dataset)
        .await
        .unwrap();
    assert_eq!(desc.index_type(), "Mystery");
    assert_eq!(desc.type_url(), "/lance.index.pb.MysteryIndexDetails");
    let error = desc.details().unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("No scalar index plugin found for name 'mystery'"),
        "{error}"
    );
}

#[tokio::test]
async fn test_describe_indices_unknown_type_empty_bitmap_has_unknown_coverage() {
    let reader = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(10), BatchCount::from(1));
    let dataset = Dataset::write(reader, "memory://", None).await.unwrap();
    let field_id = dataset.schema().field("id").unwrap().id;
    let metadata = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "mystery_idx".to_string(),
        fields: vec![field_id],
        covering_fields: vec![],
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(RoaringBitmap::new()),
        index_details: Some(Arc::new(prost_types::Any {
            type_url: "/lance.index.pb.MysteryIndexDetails".to_string(),
            value: Vec::new(),
        })),
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };

    let description = IndexDescriptionImpl::try_new(vec![metadata], &dataset)
        .await
        .unwrap();
    assert_eq!(description.index_type(), "Mystery");
    assert!(
        description.fragment_coverage().is_none(),
        "a missing plugin cannot make an empty bitmap authoritative coverage"
    );
}

#[tokio::test]
async fn test_describe_indices_empty_vector_bitmap_has_known_zero_coverage() {
    let reader = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(10), BatchCount::from(1));
    let dataset = Dataset::write(reader, "memory://", None).await.unwrap();
    let field_id = dataset.schema().field("id").unwrap().id;
    let metadata = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "vector_idx".to_string(),
        fields: vec![field_id],
        covering_fields: vec![],
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(RoaringBitmap::new()),
        index_details: Some(Arc::new(vector_index_details_default())),
        index_version: IndexType::Vector.version(),
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let expected_bitmap_size =
        u64::try_from(metadata.fragment_bitmap_serialized_size().unwrap()).unwrap();

    let description = IndexDescriptionImpl::try_new(vec![metadata], &dataset)
        .await
        .unwrap();
    assert_eq!(
        description.fragment_coverage(),
        Some(&IndexFragmentCoverage {
            covered_fragment_count: 0,
            current_fragment_count: 1,
            missing_fragment_count: 1,
            stale_fragment_count: 0,
            fragment_bitmap_size_bytes: expected_bitmap_size,
        })
    );
}

/// `fields` can list the carried columns too, but a logical description must
/// advertise only what the index can be searched on. Every binding reads this
/// list as "the index's columns" -- Python's `_default_vector_index_for_column`
/// matches on membership -- so a carried column here hands back the keyed
/// column's model for a query about the carried one.
#[tokio::test]
async fn test_index_description_reports_only_keyed_fields() {
    use lance_datagen::{BatchCount, RowCount, array};

    let test_dir = tempfile::tempdir().unwrap();
    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<arrow_array::types::Float32Type>(8.into()),
        )
        .into_reader_rows(RowCount::from(10), BatchCount::from(1));
    let dataset = Dataset::write(reader, test_dir.path().to_str().unwrap(), None)
        .await
        .unwrap();

    let vector_field_id = dataset.schema().field("vector").unwrap().id;
    let id_field_id = dataset.schema().field("id").unwrap().id;
    let mut metadata = write_vector_segment_metadata(
        &dataset,
        "vector_idx",
        vector_field_id,
        Uuid::new_v4(),
        [0_u32],
        b"segment",
    )
    .await;
    metadata.fields = vec![vector_field_id, id_field_id];
    metadata.covering_fields = vec![id_field_id];

    let description = IndexDescriptionImpl::try_new(vec![metadata], &dataset)
        .await
        .unwrap();

    assert_eq!(
        description.field_ids(),
        &[vector_field_id as u32],
        "a covered index must advertise only its keyed column"
    );
}

#[tokio::test]
async fn test_scalar_index_file_sizes_captured() {
    // Test that file sizes are captured when creating a scalar index
    let reader = gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .col("values", array::rand_utf8(ByteCount::from(10), false))
        .into_reader_rows(RowCount::from(4), BatchCount::from(1));

    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();

    // Create a scalar index
    dataset
        .create_index(
            &["values"],
            IndexType::Scalar,
            Some("test_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    // Get index metadata and verify files are populated
    let indices = dataset.load_indices().await.unwrap();
    let test_index = indices.iter().find(|idx| idx.name == "test_idx").unwrap();

    assert!(
        test_index.files.is_some(),
        "Index should have files populated"
    );
    let files = test_index.files.as_ref().unwrap();
    assert!(!files.is_empty(), "Index should have at least one file");

    // Verify each file has a positive size
    for file in files {
        assert!(
            file.size_bytes > 0,
            "File {} should have positive size",
            file.path
        );
    }

    // Verify total_size_bytes works
    let total_size = test_index.total_size_bytes();
    assert!(total_size.is_some(), "total_size_bytes should return Some");
    assert!(total_size.unwrap() > 0, "Total size should be positive");
}

#[tokio::test]
async fn test_vector_index_file_sizes_captured() {
    // Test that file sizes are captured when creating a vector index
    let reader = gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<arrow_array::types::Float32Type>(4.into()),
        )
        .into_reader_rows(RowCount::from(300), BatchCount::from(1));

    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();

    // Create vector index
    let params = VectorIndexParams::ivf_pq(1, 8, 2, MetricType::L2, 2);
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("test_vec_idx".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();

    // Get index metadata and verify files are populated
    let indices = dataset.load_indices().await.unwrap();
    let test_index = indices
        .iter()
        .find(|idx| idx.name == "test_vec_idx")
        .unwrap();

    assert!(
        test_index.files.is_some(),
        "Index should have files populated"
    );
    let files = test_index.files.as_ref().unwrap();
    assert!(!files.is_empty(), "Index should have at least one file");

    // Verify each file has a positive size
    for file in files {
        assert!(
            file.size_bytes > 0,
            "File {} should have positive size",
            file.path
        );
    }

    // Verify total_size_bytes works
    let total_size = test_index.total_size_bytes();
    assert!(total_size.is_some(), "total_size_bytes should return Some");
    assert!(total_size.unwrap() > 0, "Total size should be positive");
}

#[tokio::test]
async fn test_describe_indices_total_size() {
    // Test that describe_indices returns total_size_bytes
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("values", DataType::Utf8, false),
    ]));

    let values = StringArray::from_iter_values(["hello", "world", "foo", "bar"]);
    let record_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..4)),
            Arc::new(values),
        ],
    )
    .unwrap();

    let reader = RecordBatchIterator::new(vec![record_batch].into_iter().map(Ok), schema.clone());

    let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();

    // Create a scalar index
    dataset
        .create_index(
            &["values"],
            IndexType::Scalar,
            Some("test_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    // Use describe_indices to get index info
    let descriptions = dataset.describe_indices(None).await.unwrap();
    assert_eq!(descriptions.len(), 1);

    let desc = &descriptions[0];
    assert_eq!(desc.name(), "test_idx");
    assert_eq!(desc.rows_indexed(), 4);

    // Verify total_size_bytes is available
    let total_size = desc.total_size_bytes();
    assert!(total_size.is_some(), "total_size_bytes should be Some");
    assert!(total_size.unwrap() > 0, "Total size should be positive");
}

#[tokio::test]
async fn test_describe_indices_rows_indexed_multi_fragment() {
    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();

    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("values", array::rand_utf8(ByteCount::from(8), false))
        .into_reader_rows(RowCount::from(10), BatchCount::from(3));

    let mut dataset = Dataset::write(
        reader,
        test_uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            max_rows_per_group: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 3);

    dataset
        .create_index(
            &["values"],
            IndexType::Scalar,
            Some("multi_frag_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let descriptions = dataset.describe_indices(None).await.unwrap();
    assert_eq!(descriptions.len(), 1);
    assert_eq!(descriptions[0].name(), "multi_frag_idx");
    assert_eq!(
        descriptions[0].rows_indexed(),
        30,
        "rows_indexed should sum logical rows across all indexed fragments"
    );
}

#[tokio::test]
async fn test_describe_indices_rows_indexed_with_deletions() {
    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();

    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("values", array::rand_utf8(ByteCount::from(8), false))
        .into_reader_rows(RowCount::from(20), BatchCount::from(1));

    let mut dataset = Dataset::write(reader, test_uri, None).await.unwrap();
    dataset.delete("id >= 15").await.unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 15);

    dataset
        .create_index(
            &["values"],
            IndexType::Scalar,
            Some("deleted_rows_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let descriptions = dataset.describe_indices(None).await.unwrap();
    assert_eq!(descriptions.len(), 1);
    assert_eq!(descriptions[0].name(), "deleted_rows_idx");
    assert_eq!(
        descriptions[0].rows_indexed(),
        15,
        "rows_indexed should use logical rows (physical_rows - num_deleted_rows)"
    );
}

#[tokio::test]
async fn test_describe_indices_rows_indexed_stale_bitmap_fragment() {
    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();

    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("vector", array::rand_vec::<Float32Type>(8.into()))
        .into_reader_rows(RowCount::from(10), BatchCount::from(2));

    let mut dataset = Dataset::write(
        reader,
        test_uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            max_rows_per_group: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 2);

    let field_id = dataset.schema().field("vector").unwrap().id;
    let stale_segment = write_vector_segment_metadata(
        &dataset,
        "vector_idx",
        field_id,
        Uuid::new_v4(),
        [0_u32, 1_u32, 999_u32],
        b"stale-bitmap-segment",
    )
    .await;

    dataset
        .commit_existing_index_segments(
            "vector_idx",
            "vector",
            vec![segment_from_metadata(&stale_segment)],
        )
        .await
        .unwrap();

    let descriptions = dataset.describe_indices(None).await.unwrap();
    assert_eq!(descriptions.len(), 1);
    assert_eq!(descriptions[0].name(), "vector_idx");
    assert_eq!(
        descriptions[0].rows_indexed(),
        20,
        "stale bitmap entries for missing fragments should be skipped without failing"
    );
    assert_eq!(
        descriptions[0].fragment_coverage(),
        Some(&IndexFragmentCoverage {
            covered_fragment_count: 2,
            current_fragment_count: 2,
            missing_fragment_count: 0,
            stale_fragment_count: 1,
            fragment_bitmap_size_bytes: u64::try_from(
                stale_segment.fragment_bitmap_serialized_size().unwrap(),
            )
            .unwrap(),
        })
    );
}

#[tokio::test]
async fn test_scalar_index_create_does_not_list_files() {
    let test_dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("category", DataType::Int32, false),
    ]));
    let ids = Int32Array::from_iter_values(0..128);
    let categories = Int32Array::from_iter_values((0..128).map(|value| value % 8));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(categories)]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(reader, test_dir.as_str(), None)
        .await
        .unwrap();
    let io_tracker = dataset
        .table_state
        .object_store
        .as_ref()
        .io_tracker()
        .clone();

    io_tracker.incremental_stats();
    dataset
        .create_index(
            &["category"],
            IndexType::Bitmap,
            Some("category_bitmap".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let stats = io_tracker.incremental_stats();
    let list_stats = list_io_stats(&stats);
    assert_io_eq!(
        list_stats,
        read_iops,
        0,
        "new scalar index files should be reported by writer return values"
    );
}

#[tokio::test]
async fn test_vector_index_create_does_not_list_files() {
    let test_dir = TempStrDir::default();
    let dimension = 8;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dimension,
            ),
            false,
        ),
    ]));
    let ids = Int32Array::from_iter_values(0..256);
    let vectors = (0..256)
        .map(|row| {
            Some(
                (0..dimension)
                    .map(|dim| Some((row * dimension + dim) as f32))
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    let vector_array =
        FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(vectors, dimension);
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(vector_array)]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(reader, test_dir.as_str(), None)
        .await
        .unwrap();
    let io_tracker = dataset
        .table_state
        .object_store
        .as_ref()
        .io_tracker()
        .clone();

    io_tracker.incremental_stats();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_ivf_flat".to_string()),
            &VectorIndexParams::ivf_flat(4, MetricType::L2),
            true,
        )
        .await
        .unwrap();

    let stats = io_tracker.incremental_stats();
    let list_stats = list_io_stats(&stats);
    assert_io_eq!(
        list_stats,
        read_iops,
        0,
        "new V3 vector index files should be reported by builder return values"
    );
}

#[tokio::test]
async fn test_index_file_sizes_through_lifecycle() {
    use crate::dataset::WriteDestination;
    use crate::dataset::optimize::{CompactionOptions, compact_files, remapping};
    use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;

    // Create initial dataset with columns for different index types
    let data = gen_batch()
        .col("int_col", array::step::<Int32Type>())
        .col("str_col", array::rand_utf8(8.into(), false))
        .col(
            "vec_col",
            array::rand_vec::<Float32Type>(Dimension::from(32)),
        )
        .into_reader_rows(RowCount::from(1000), BatchCount::from(1));

    let test_dir = TempStrDir::default();
    let mut dataset = Dataset::write(
        data,
        test_dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 200, // Multiple fragments for compaction
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Create BTree index
    dataset
        .create_index(
            &["int_col"],
            IndexType::BTree,
            Some("btree_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    // Create Bitmap index
    dataset
        .create_index(
            &["int_col"],
            IndexType::Bitmap,
            Some("bitmap_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    // Create Inverted index for text search
    dataset
        .create_index(
            &["str_col"],
            IndexType::Inverted,
            Some("inverted_idx".to_string()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    // Validate files are populated after creation
    assert_all_indices_have_files(&dataset, "after initial creation").await;

    // Append more data
    let more_data = gen_batch()
        .col("int_col", array::step::<Int32Type>())
        .col("str_col", array::rand_utf8(8.into(), false))
        .col(
            "vec_col",
            array::rand_vec::<Float32Type>(Dimension::from(32)),
        )
        .into_reader_rows(RowCount::from(500), BatchCount::from(1));

    Dataset::write(
        more_data,
        WriteDestination::Dataset(Arc::new(dataset.clone())),
        Some(WriteParams {
            max_rows_per_file: 200,
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    dataset = DatasetBuilder::from_uri(test_dir.as_str())
        .load()
        .await
        .unwrap();

    // Optimize indices (triggers update/merge)
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();

    // Validate files are still populated after optimize
    assert_all_indices_have_files(&dataset, "after optimize_indices").await;

    // Run compaction with deferred remap
    let options = CompactionOptions {
        target_rows_per_fragment: 500,
        defer_index_remap: true,
        ..Default::default()
    };

    compact_files(&mut dataset, options.clone(), None)
        .await
        .unwrap();

    // Check if frag reuse index exists (indicates remap is needed)
    if dataset
        .load_index_by_name(FRAG_REUSE_INDEX_NAME)
        .await
        .unwrap()
        .is_some()
    {
        // Remap each index
        remapping::remap_column_index(&mut dataset, &["int_col"], Some("btree_idx".to_string()))
            .await
            .unwrap();

        remapping::remap_column_index(&mut dataset, &["int_col"], Some("bitmap_idx".to_string()))
            .await
            .unwrap();

        remapping::remap_column_index(&mut dataset, &["str_col"], Some("inverted_idx".to_string()))
            .await
            .unwrap();

        // Validate files are populated after remap
        assert_all_indices_have_files(&dataset, "after remap").await;
    }
}

#[tokio::test]
async fn test_btree_index_iops() {
    // Test that querying a BTree index uses minimal IOPs (no HEAD requests)
    let test_dir = TempStrDir::default();

    // Create dataset with a column suitable for BTree index
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("value", DataType::Int32, false),
    ]));

    let num_rows = 1000;
    let ids = Int32Array::from_iter_values(0..num_rows);
    let values = Int32Array::from_iter_values((0..num_rows).map(|i| i % 100));

    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(values)]).unwrap();

    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(reader, test_dir.as_str(), None)
        .await
        .unwrap();

    // Create BTree index
    dataset
        .create_index(
            &["value"],
            IndexType::BTree,
            Some("btree_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Re-open dataset fresh to avoid cached state
    let dataset = DatasetBuilder::from_uri(test_dir.as_str())
        .load()
        .await
        .unwrap();

    // Reset IO stats before query
    let _ = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental();

    // Query using the BTree index
    let results = dataset
        .scan()
        .filter("value = 50")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert!(results.num_rows() > 0);

    // Verify IOPs - should be minimal (no HEAD requests)
    let stats = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental();
    // We expect reads for: index metadata + index pages + data files
    // The key assertion is that we don't have extra HEAD requests
    assert_io_lt!(
        stats,
        read_iops,
        10,
        "BTree index query should use minimal IOPs"
    );
}

#[tokio::test]
async fn test_bitmap_index_iops() {
    // Test that querying a Bitmap index uses minimal IOPs (no HEAD requests)
    let test_dir = TempStrDir::default();

    // Create dataset with low-cardinality column for Bitmap index
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("category", DataType::Int32, false),
    ]));

    let num_rows = 1000;
    let ids = Int32Array::from_iter_values(0..num_rows);
    // Low cardinality - only 10 unique values
    let categories = Int32Array::from_iter_values((0..num_rows).map(|i| i % 10));

    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(categories)]).unwrap();

    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(reader, test_dir.as_str(), None)
        .await
        .unwrap();

    // Create Bitmap index
    dataset
        .create_index(
            &["category"],
            IndexType::Bitmap,
            Some("bitmap_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Re-open dataset fresh
    let dataset = DatasetBuilder::from_uri(test_dir.as_str())
        .load()
        .await
        .unwrap();

    // Reset IO stats before query
    let _ = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental();

    // Query using the Bitmap index
    let results = dataset
        .scan()
        .filter("category = 5")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert!(results.num_rows() > 0);

    // Verify IOPs
    let stats = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental();
    assert_io_lt!(
        stats,
        read_iops,
        10,
        "Bitmap index query should use minimal IOPs"
    );
}

#[tokio::test]
async fn test_inverted_index_iops() {
    // Test that querying an Inverted (FTS) index uses minimal IOPs
    let test_dir = TempStrDir::default();

    // Create dataset with text column for Inverted index
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));

    let num_rows = 100;
    let ids = Int32Array::from_iter_values(0..num_rows);
    let texts = StringArray::from_iter_values((0..num_rows).map(|i| {
        if i % 3 == 0 {
            format!("hello world document {}", i)
        } else if i % 3 == 1 {
            format!("goodbye universe text {}", i)
        } else {
            format!("random content item {}", i)
        }
    }));

    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(texts)]).unwrap();

    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(reader, test_dir.as_str(), None)
        .await
        .unwrap();

    // Create Inverted index
    let params = InvertedIndexParams::default();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("inverted_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();

    // Re-open dataset fresh
    let dataset = DatasetBuilder::from_uri(test_dir.as_str())
        .load()
        .await
        .unwrap();

    // Reset IO stats before query
    let _ = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental();

    // Query using the Inverted index (full-text search)
    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("hello".to_string()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert!(results.num_rows() > 0);

    // Verify IOPs. The deferred DocSet loads per-doc num_tokens/row_ids on
    // first use rather than eagerly at index open, so a cold (un-prewarmed)
    // query opens the docs file on demand — a couple more IOPs than the
    // eager path, but constant and only on the first query (prewarm or a
    // warm cache serve it with zero IO).
    let stats = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental();
    assert_io_lt!(
        stats,
        read_iops,
        18,
        "Inverted index query should use minimal IOPs"
    );
}

#[tokio::test]
async fn test_ivf_pq_index_iops() {
    // Test that querying an IVF_PQ vector index uses minimal IOPs
    let test_dir = TempStrDir::default();

    // Create dataset with vector column
    let dimension = 32;
    let num_rows = 1000;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dimension,
            ),
            false,
        ),
    ]));

    let ids = Int32Array::from_iter_values(0..num_rows);
    let vectors: Vec<Option<Vec<Option<f32>>>> = (0..num_rows)
        .map(|i| {
            Some(
                (0..dimension)
                    .map(|j| Some((i * dimension + j) as f32 / 1000.0))
                    .collect(),
            )
        })
        .collect();
    let vector_array =
        FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(vectors, dimension);

    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(vector_array)]).unwrap();

    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(reader, test_dir.as_str(), None)
        .await
        .unwrap();

    // Create IVF_PQ index
    let params = VectorIndexParams::ivf_pq(4, 8, 4, MetricType::L2, 50);
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("ivf_pq_idx".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();

    // Re-open dataset fresh
    let dataset = DatasetBuilder::from_uri(test_dir.as_str())
        .load()
        .await
        .unwrap();

    // Do a full scan to warm up data file metadata
    let _ = dataset.scan().try_into_batch().await.unwrap();

    // Reset IO stats before query
    let _ = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental();

    // Query using the IVF_PQ index (KNN search)
    let query_vector: Vec<f32> = (0..dimension).map(|i| i as f32 / 1000.0).collect();
    let results = dataset
        .scan()
        .nearest("vector", &Float32Array::from(query_vector), 10)
        .unwrap()
        .minimum_nprobes(2)
        .maximum_nprobes(2)
        .try_into_batch()
        .await
        .unwrap();
    assert!(results.num_rows() > 0);

    // Verify IOPs
    let stats = dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental();
    assert_io_lt!(
        stats,
        read_iops,
        17,
        "IVF_PQ index query should use minimal IOPs"
    );
}

#[tokio::test]
async fn test_describe_indices_returns_correct_vector_index_type() {
    const DIM: i32 = 8;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIM),
            true,
        ),
    ]));

    let data = generate_random_array(256 * DIM as usize);
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..256)),
            Arc::new(FixedSizeListArray::try_new_from_values(data, DIM).unwrap()),
        ],
    )
    .unwrap();

    let test_dir = TempStrDir::default();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let mut dataset = Dataset::write(reader, &test_dir, None).await.unwrap();

    // Create IVF_FLAT index
    let params = VectorIndexParams::ivf_flat(2, MetricType::L2);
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

    // Reload dataset and call describe_indices
    let dataset = Dataset::open(&test_dir).await.unwrap();
    let descriptions = dataset.describe_indices(None).await.unwrap();

    assert_eq!(descriptions.len(), 1);
    let desc = &descriptions[0];
    assert_eq!(desc.name(), "vector_idx");
    // This should be "IVF_FLAT", not "Unknown"
    assert_eq!(desc.index_type(), "IVF_FLAT");
    assert!(!desc.field_ids().is_empty());
}

#[rstest]
#[case::empty_first(true)]
#[case::empty_last(false)]
#[tokio::test]
async fn test_index_statistics_from_segments(#[case] is_empty_first: bool) {
    let test_dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "status",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..8))],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone());
    let mut dataset = Dataset::write(
        reader,
        &test_dir,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragment_ids: Vec<_> = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
    let empty_segment =
        CreateIndexBuilder::new(&mut dataset, &["status"], IndexType::Bitmap, &params)
            .name("status_idx".to_string())
            .fragments(Vec::new())
            .execute_uncommitted()
            .await
            .unwrap();
    assert!(empty_segment.fragment_bitmap.as_ref().unwrap().is_empty());
    let empty_uuid = empty_segment.uuid;
    let mut segments = Vec::new();
    for fragment_id in fragment_ids {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["status"], IndexType::Bitmap, &params)
                .name("status_idx".to_string())
                .fragments(vec![fragment_id])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    if is_empty_first {
        segments.insert(0, empty_segment);
    } else {
        segments.push(empty_segment);
    }
    dataset
        .commit_existing_index_segments("status_idx", "status", segments.clone())
        .await
        .unwrap();
    assert_eq!(segments.len(), 5);

    let index_uuids: Vec<_> = segments.iter().rev().map(|segment| segment.uuid).collect();
    let mut statistics = dataset
        .index_segment_statistics("status_idx", &index_uuids)
        .await
        .unwrap();
    assert_eq!(
        statistics
            .iter()
            .map(|statistics| statistics.index_uuid)
            .collect::<Vec<_>>(),
        index_uuids
    );
    let empty_statistics = statistics
        .iter()
        .find(|statistics| statistics.index_uuid == empty_uuid)
        .unwrap();
    assert!(empty_statistics.index_type_uri.is_empty());
    assert_eq!(empty_statistics.statistics, json!({}));
    for result in &statistics {
        let encoded = serde_json::to_string(&result).unwrap();
        assert_eq!(
            serde_json::from_str::<IndexSegmentStatistics>(&encoded).unwrap(),
            *result
        );
    }
    let expected: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("status_idx").await.unwrap()).unwrap();
    let actual: serde_json::Value = serde_json::from_str(
        &dataset
            .index_statistics_from_segments("status_idx", statistics.clone())
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(actual["index_type"], "Bitmap");
    assert_eq!(actual["num_segments"], 5);
    assert_eq!(actual["num_indexed_rows"], 8);
    assert_eq!(actual["num_unindexed_rows"], 0);
    let empty_position = usize::from(!is_empty_first) * 4;
    assert_eq!(actual["indices"][empty_position], json!({}));
    assert_eq!(actual["segments"][empty_position], json!({}));

    let mut duplicate = statistics.clone();
    duplicate[1] = duplicate[0].clone();
    let mut foreign = statistics.clone();
    foreign[0].index_uuid = Uuid::new_v4();
    let mut stale = statistics.clone();
    stale[0].read_version += 1;
    for (invalid, expected_message) in [
        (
            Vec::new(),
            "Expected 5 segment statistics for index status_idx, got 0",
        ),
        (
            statistics[..4].to_vec(),
            "Expected 5 segment statistics for index status_idx, got 4",
        ),
        (
            duplicate,
            "Duplicate segment statistics for index status_idx",
        ),
        (
            foreign,
            "does not belong to index status_idx at this snapshot",
        ),
        (stale, "statistics are from dataset version"),
    ] {
        let error = dataset
            .index_statistics_from_segments("status_idx", invalid)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(expected_message), "{error}");
    }
    let unknown_uuid = Uuid::new_v4();
    let error = dataset
        .index_segment_statistics("status_idx", &[unknown_uuid])
        .await
        .unwrap_err();
    assert!(matches!(error, Error::IndexNotFound { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains(&format!("name=status_idx, uuid={unknown_uuid}")),
        "{error}"
    );
    for (invalid_uuids, expected_message) in [
        (Vec::new(), "At least one index segment UUID is required"),
        (
            vec![index_uuids[0], index_uuids[0]],
            "Duplicate index segment UUID",
        ),
    ] {
        let error = dataset
            .index_segment_statistics("status_idx", &invalid_uuids)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(expected_message), "{error}");
    }
    let error = dataset
        .index_statistics_from_segments("missing", statistics.clone())
        .await
        .unwrap_err();
    assert!(matches!(error, Error::IndexNotFound { .. }), "{error}");
    assert!(error.to_string().contains("name=missing"), "{error}");

    dataset.delete("status = 0").await.unwrap();
    let index_uuids: Vec<_> = dataset
        .load_indices_by_name("status_idx")
        .await
        .unwrap()
        .iter()
        .map(|metadata| metadata.uuid)
        .collect();
    statistics.retain(|statistics| index_uuids.contains(&statistics.index_uuid));
    assert_eq!(statistics.len(), 4);
    let error = dataset
        .index_statistics_from_segments("status_idx", statistics)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("statistics are from dataset version"),
        "{error}"
    );
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let dataset = Dataset::write(
        reader,
        &test_dir,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let statistics = dataset
        .index_segment_statistics("status_idx", &index_uuids)
        .await
        .unwrap();
    let expected: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("status_idx").await.unwrap()).unwrap();
    let actual: serde_json::Value = serde_json::from_str(
        &dataset
            .index_statistics_from_segments("status_idx", statistics)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(actual["num_indexed_rows"], 7);
    assert_eq!(actual["num_unindexed_rows"], 8);
}

#[tokio::test]
async fn test_index_statistics_from_segments_rejects_system_index() {
    let data = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(8), BatchCount::from(1));
    let mut dataset = Dataset::write(
        data,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 4,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let metadata = dataset
        .load_index_by_name(FRAG_REUSE_INDEX_NAME)
        .await
        .unwrap()
        .unwrap();
    let error = dataset
        .index_segment_statistics(FRAG_REUSE_INDEX_NAME, &[metadata.uuid])
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("Segment statistics are not supported for system indexes"),
        "{error}"
    );
    let error = dataset
        .index_statistics_from_segments(
            FRAG_REUSE_INDEX_NAME,
            vec![IndexSegmentStatistics {
                read_version: dataset.manifest.version,
                index_uuid: metadata.uuid,
                index_type_uri: String::new(),
                statistics: json!({}),
            }],
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("Segment statistics are not supported for system indexes"),
        "{error}"
    );
}

#[tokio::test]
async fn test_index_statistics_from_segments_requires_migration() {
    let test_dir = copy_test_data_to_tmp("v0.21.0/bad_index_fragment_bitmap").unwrap();
    let test_uri = test_dir.path_str();
    let mut dataset = Dataset::open(&test_uri).await.unwrap();
    let original_version = dataset.manifest.version;
    let metadata = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let index_uuids: Vec<_> = metadata.iter().map(|metadata| metadata.uuid).collect();
    let statistics = dataset
        .index_segment_statistics("vector_idx", &index_uuids)
        .await
        .unwrap();
    let error = dataset
        .index_statistics_from_segments("vector_idx", statistics)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::Index { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("collect index statistics in non-distributed mode to migrate"),
        "{error}"
    );
    assert_eq!(dataset.manifest.version, original_version);
    let reopened = Dataset::open(&test_uri).await.unwrap();
    assert_eq!(reopened.manifest.version, original_version);
    let reopened_metadata = reopened.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(
        reopened_metadata
            .iter()
            .map(|metadata| &metadata.fragment_bitmap)
            .collect::<Vec<_>>(),
        metadata
            .iter()
            .map(|metadata| &metadata.fragment_bitmap)
            .collect::<Vec<_>>()
    );

    let expected: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("vector_idx").await.unwrap()).unwrap();
    dataset.checkout_latest().await.unwrap();
    assert!(dataset.manifest.version > original_version);
    let statistics = dataset
        .index_segment_statistics("vector_idx", &index_uuids)
        .await
        .unwrap();
    let actual: serde_json::Value = serde_json::from_str(
        &dataset
            .index_statistics_from_segments("vector_idx", statistics)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(actual, expected);
}

#[rstest]
#[case::same_declaration(false, "b", true)]
#[case::different_carried_field(false, "c", false)]
#[case::same_fields_different_carried_field(true, "c", false)]
#[tokio::test]
async fn test_index_description_reads_segments_in_either_layout(
    #[case] first_keys_only: bool,
    #[case] carried_by_second: &str,
    #[case] describes: bool,
) {
    let dataset = write_btree_table("memory://", &["a"], None).await;
    let [a, b, carried] =
        ["a", "b", carried_by_second].map(|name| dataset.schema().field_id(name).unwrap());
    let plain = dataset.load_indices().await.unwrap()[0].clone();
    let first = IndexMetadata {
        fields: if first_keys_only { vec![a] } else { vec![a, b] },
        covering_fields: vec![b],
        ..plain.clone()
    };
    let keys_only = IndexMetadata {
        uuid: Uuid::new_v4(),
        fields: vec![a],
        covering_fields: vec![carried],
        ..plain
    };

    let description = IndexDescriptionImpl::try_new(vec![first, keys_only], &dataset).await;

    if !describes {
        let Err(error) = description else {
            panic!("segments that carry different fields must not describe one index");
        };
        assert!(
            error
                .to_string()
                .contains("should declare identical keyed and carried fields"),
            "unexpected error: {error}"
        );
        return;
    }
    assert_eq!(description.unwrap().field_ids(), [a as u32]);
}

#[tokio::test]
async fn test_index_scan_statistics_fragment_union_and_overlay_slots() {
    let data = |rows: std::ops::Range<i32>| {
        let batch = arrow_array::record_batch!(
            ("id", Int32, rows.clone().collect::<Vec<_>>()),
            ("payload", Int32, rows.collect::<Vec<_>>())
        )
        .unwrap();
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema())
    };
    let mut dataset = Dataset::write(
        data(0..14),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 8,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let field = dataset.schema().field("id").unwrap().id;
    let segment = |ids: &[u32]| IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "scan_idx".into(),
        fields: vec![field],
        covering_fields: vec![],
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(ids.iter().copied().collect()),
        index_details: Some(Arc::new(
            prost_types::Any::from_msg(&BTreeIndexDetails::default()).unwrap(),
        )),
        index_version: IndexType::BTree.version(),
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let segments = vec![segment(&[0, 1, 99]), segment(&[1])];
    dataset.delete("id = 9").await.unwrap();
    dataset.append(data(14..18), None).await.unwrap();
    persist_fixture(&mut dataset, segments).await;

    let mut manifest = dataset.manifest.as_ref().clone();
    let version = manifest.version;
    let fragments = Arc::make_mut(&mut manifest.fragments);
    let payload = dataset.schema().field("payload").unwrap().id;
    let base_bytes = fragments
        .iter()
        .flat_map(|fragment| &fragment.files)
        .map(|file| file.file_size_bytes.get().unwrap().get())
        .sum::<u64>();
    let overlay_bytes = fragments[1].files[0].file_size_bytes.get().unwrap().get();
    // Offset 1 is deleted and appears in two overlays and two segment masks.
    for (ordinal, field, offsets) in [
        (0, field, vec![1, 2]),
        (1, payload, vec![3]),
        (0, field, vec![1]),
    ] {
        let mut file = fragments[1].files[0].clone();
        file.path = format!("overlay_{ordinal}.lance");
        file.fields = vec![field].into();
        file.column_indices = vec![0].into();
        fragments[1].overlays.push(DataOverlayFile {
            data_file: file,
            coverage: OverlayCoverage::Shared(Arc::new(offsets.into_iter().collect())),
            committed_version: version - 1,
        });
    }
    let residual_bytes = fragments[2].files[0].file_size_bytes.get().unwrap();
    dataset.manifest = Arc::new(manifest);
    let stats = dataset
        .index_scan_statistics("scan_idx", IndexScanStatisticsOptions::default())
        .await
        .unwrap();
    assert_eq!(stats.fragment_count, 3);
    assert_eq!(stats.live_rows, Some(17));
    assert_eq!(stats.deleted_rows, Some(1));
    assert_eq!(stats.total_data_bytes, Some(base_bytes + 2 * overlay_bytes));
    assert_eq!(stats.total_index_bytes, None);
    assert_eq!(stats.segments[0].covered_fragment_live_rows, Some(13));
    assert_eq!(stats.segments[1].covered_fragment_live_rows, Some(5));
    assert_eq!(stats.segments[1].covered_fragment_deleted_rows, Some(1));
    let coverage = stats.coverage.unwrap();
    assert_eq!(coverage.covered_fragment_count, 2);
    assert_eq!(coverage.covered_fragment_live_rows, Some(13));
    assert_eq!(coverage.uncovered_fragment_live_rows, Some(4));
    assert_eq!(coverage.covered_live_row_ratio, Some(13.0 / 17.0));
    assert_eq!(coverage.uncovered_data_bytes, Some(residual_bytes.get()));
    assert_eq!(coverage.uncovered_fragment_ids, [2].into_iter().collect());
    assert_eq!(coverage.overlay_stale_row_slots, 2);

    let manifest = Arc::make_mut(&mut dataset.manifest);
    let fragments = Arc::make_mut(&mut manifest.fragments);
    fragments[0].physical_rows = None;
    fragments[0].files[0].file_size_bytes = None.into();
    fragments[1]
        .deletion_file
        .as_mut()
        .unwrap()
        .num_deleted_rows = None;
    // A current file-less fragment can still carry a known row count.
    fragments[2].files.clear();
    let stats = dataset
        .index_scan_statistics("scan_idx", IndexScanStatisticsOptions::default())
        .await
        .unwrap();
    assert_eq!(stats.live_rows, None);
    assert_eq!(stats.deleted_rows, None);
    assert_eq!(stats.total_data_bytes, None);
    let coverage = stats.coverage.unwrap();
    assert_eq!(coverage.covered_fragment_live_rows, None);
    assert_eq!(coverage.uncovered_fragment_live_rows, Some(4));
    assert_eq!(coverage.uncovered_data_bytes, Some(0));
    assert_eq!(coverage.covered_live_row_ratio, None);
}

#[rstest]
#[case::all_sizes_recorded(Some(101), false)]
#[case::duplicate_size_missing(None, false)]
#[case::conflicting_sizes(Some(303), false)]
#[case::covered_size_missing(Some(101), true)]
#[tokio::test]
async fn test_index_scan_statistics_counts_unique_data_files(
    #[case] duplicate_size: Option<u64>,
    #[case] covered_size_missing: bool,
) {
    let batch = arrow_array::record_batch!(("id", Int32, [0, 1, 2, 3, 4, 5])).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let name = "unique_data_files";
    let segment = dataset
        .create_index_builder(&["id"], IndexType::Scalar, &params)
        .name(name.into())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let manifest = Arc::make_mut(&mut dataset.manifest);
    let fragments = Arc::make_mut(&mut manifest.fragments);
    let base_bytes =
        |fragment: &Fragment| u64::from(fragment.files[0].file_size_bytes.get().unwrap());
    let covered_bytes = base_bytes(&fragments[0]);
    let uncovered_bytes = base_bytes(&fragments[1]) + base_bytes(&fragments[2]);
    let make_overlay = |fragment: &Fragment, base_id, size: Option<u64>| {
        let mut file = fragment.files[0].clone();
        file.path = "shared-overlay.lance".to_string();
        file.base_id = base_id;
        file.file_size_bytes = size.and_then(NonZeroU64::new).into();
        DataOverlayFile {
            data_file: file,
            coverage: OverlayCoverage::Shared(Arc::new([0].into_iter().collect())),
            committed_version: manifest.version,
        }
    };
    for (fragment, size) in fragments
        .iter_mut()
        .zip([Some(101), duplicate_size, Some(101)])
    {
        let overlay = make_overlay(fragment, None, size);
        fragment.overlays.push(overlay);
    }
    let other_base = make_overlay(&fragments[2], Some(42), Some(202));
    fragments[2].overlays.push(other_base);
    if covered_size_missing {
        fragments[0].files[0].file_size_bytes = None.into();
    }
    persist_fixture(&mut dataset, vec![segment]).await;
    let stats = dataset
        .index_scan_statistics(name, IndexScanStatisticsOptions::default())
        .await;
    if duplicate_size == Some(303) {
        let error = stats.unwrap_err();
        assert!(matches!(error, Error::Index { .. }), "{error}");
        let message = error.to_string();
        assert!(message.contains("inconsistent recorded sizes"), "{message}");
        assert!(message.contains("shared-overlay.lance"), "{message}");
        return;
    }
    let stats = stats.unwrap();
    assert_eq!(
        stats.total_data_bytes,
        (!covered_size_missing).then_some(covered_bytes + uncovered_bytes + 101 + 202)
    );
    let coverage = stats.coverage.unwrap();
    assert_eq!(
        coverage.covered_data_bytes,
        (!covered_size_missing).then_some(covered_bytes + 101)
    );
    assert_eq!(
        coverage.uncovered_fragment_ids,
        [1, 2].into_iter().collect()
    );
    assert_eq!(
        coverage.uncovered_data_bytes,
        Some(uncovered_bytes + 101 + 202)
    );
}

#[derive(Debug)]
struct ScanStatisticsStore(Arc<Mutex<ProxyObjectStorePolicy>>);

impl WrappingObjectStore for ScanStatisticsStore {
    fn wrap(
        &self,
        _storage_prefix: &str,
        original: Arc<dyn object_store::ObjectStore>,
    ) -> Arc<dyn object_store::ObjectStore> {
        Arc::new(ProxyObjectStore::new(original, self.0.clone()))
    }

    fn wrap_paginated(
        &self,
        _store_prefix: &str,
        _original: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        None
    }
}

type ScanRequests = Arc<Mutex<Vec<(String, object_store::path::Path)>>>;

fn observe_scan_requests(dataset: &Dataset) -> (Dataset, ScanRequests) {
    let requests = Arc::new(Mutex::new(Vec::new()));
    let mut policy = ProxyObjectStorePolicy::new();
    let tracked = requests.clone();
    policy.set_before_policy(
        "record all requests",
        Arc::new(move |method, path| {
            tracked
                .lock()
                .unwrap()
                .push((method.to_string(), path.clone()));
            Ok(())
        }),
    );
    let tracked = dataset
        .with_object_store_wrappers([Arc::new(ScanStatisticsStore(Arc::new(Mutex::new(policy))))
            as Arc<dyn WrappingObjectStore>]);
    (tracked, requests)
}

fn assert_only_manifest_requests(dataset: &Dataset, requests: &ScanRequests) {
    let requests = requests.lock().unwrap();
    for (method, path) in requests.iter() {
        assert!(matches!(method.as_str(), "get_opts" | "get_ranges"));
        assert_eq!(path, &dataset.manifest_location().path);
    }
}

#[rstest]
#[case::addresses(false, DistanceType::L2)]
#[case::stable_ids(true, DistanceType::L2)]
#[case::cosine_null_element(false, DistanceType::Cosine)]
#[tokio::test]
async fn test_index_scan_statistics_missing_live_rows(
    #[case] stable_ids: bool,
    #[case] metric: DistanceType,
) {
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        (0..20).map(|id| match id {
            10 if metric == DistanceType::Cosine => Some([Some(1.0), None]),
            11 => None,
            13 => Some([Some(f32::NAN), Some(1.0)]),
            _ => Some([Some(id as f32), Some(1.0)]),
        }),
        2,
    );
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from_iter_values(0..20)) as _),
        ("vector", Arc::new(vectors) as _),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 5,
            enable_stable_row_ids: stable_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = VectorIndexParams::ivf_flat(1, metric);
    let mut segments = Vec::new();
    for (indexed, claimed) in [(vec![0, 1], vec![0, 1, 2]), (vec![1], vec![1, 2])] {
        let mut segment =
            CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::IvfFlat, &params)
                .name("vector_idx".to_owned())
                .fragments(indexed)
                .execute_uncommitted()
                .await
                .unwrap();
        segment.fragment_bitmap = Some(claimed.into_iter().collect());
        segments.push(segment);
    }
    dataset.delete("id = 6 OR id = 12").await.unwrap();

    let defaults = IndexScanStatisticsOptions::default();
    let options = defaults.with_coverage_gaps(true);

    let vector_field = dataset.schema().field("vector").unwrap().id;
    let schema = dataset.schema().project_by_ids(&[vector_field], true);
    let mut writer = dataset
        .get_fragment(2)
        .unwrap()
        .write_overlay(&schema)
        .await
        .unwrap();
    let address = u64::from(RowAddress::new_from_parts(2, 4));
    let overlay = RecordBatch::try_from_iter_with_nullable([
        (
            ROW_ADDR,
            Arc::new(arrow_array::UInt64Array::from(vec![address])) as _,
            false,
        ),
        ("vector", batch["vector"].slice(14, 1), true),
    ])
    .unwrap();
    writer.write_batch(&overlay).await.unwrap();
    let group = writer.finish().await.unwrap().unwrap();
    let read_version = dataset.manifest.version;
    let mut dataset = Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset)),
        Operation::DataOverlay {
            groups: vec![DataOverlayGroup {
                fragment_id: 2,
                overlays: group.overlays,
            }],
        },
        Some(read_version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap();
    // Both segments hold fragment 1. Neither holds fragment 2, despite
    // their registered coverage. Install the overlapping manifest last,
    // since ordinary writes try to repair overlapping coverage.
    persist_fixture(&mut dataset, segments).await;
    let (tracked, requests) = observe_scan_requests(&dataset);
    let baseline = tracked
        .index_scan_statistics("vector_idx", defaults)
        .await
        .unwrap();
    assert_only_manifest_requests(&tracked, &requests);
    assert_eq!(baseline.coverage.unwrap().missing_live_rows, None);

    let results = tracked
        .index_scan_statistics_many(
            &["vector_idx".to_owned(), "vector_idx".to_owned()],
            options.with_segment_stats(true),
        )
        .await
        .unwrap();
    assert_eq!(results.len(), 2);
    for stats in results {
        let coverage = stats.coverage.unwrap();
        assert_eq!(coverage.missing_live_rows, Some(1));
        assert_eq!(coverage.overlay_stale_row_slots, 1);
        assert_eq!(coverage.uncovered_fragment_live_rows, Some(5));
        assert_eq!(coverage.covered_fragment_live_rows, Some(13));
    }
}

#[rstest]
#[case::v0_21_0_vector_marker(false, false)]
#[case::v0_18_2_pre_details_manifest(true, false)]
#[case::v0_21_0_stable_row_ids(false, true)]
#[tokio::test]
async fn test_index_scan_statistics_reads_only_pinned_manifest(
    #[case] pre_details: bool,
    #[case] stable_row_ids: bool,
) {
    let fixture = if stable_row_ids {
        "v0.21.0/bad_index_fragment_bitmap_stable_row_ids"
    } else {
        "v0.21.0/bad_index_fragment_bitmap"
    };
    let temp = copy_test_data_to_tmp(fixture).unwrap();
    let mut dataset = DatasetBuilder::from_uri(temp.path_str())
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, 4);
    assert_eq!(dataset.manifest.uses_stable_row_ids(), stable_row_ids);
    if pre_details {
        // Reproduce the 0.18.2 manifest with the fixture's unchanged IVF-PQ files.
        let mut segments = raw_manifest_indices(&dataset).await;
        for segment in &mut segments {
            assert_eq!(segment.index_version, 0);
            segment.index_details = None;
            segment.files = None;
        }
        persist_fixture(&mut dataset, segments).await;
    }
    let original = raw_manifest_indices(&dataset).await;
    if pre_details {
        assert!(
            original
                .iter()
                .all(|segment| { segment.index_details.is_none() && segment.files.is_none() })
        );
    }
    let name = &original[0].name;
    assert_eq!(original.len(), 2);
    let uuid_for_coverage = |ids: &[u32]| {
        let bitmap: RoaringBitmap = ids.iter().copied().collect();
        original
            .iter()
            .find(|index| index.fragment_bitmap.as_ref() == Some(&bitmap))
            .unwrap()
            .uuid
    };
    let full = uuid_for_coverage(&[0]);
    let delta = uuid_for_coverage(&[0, 1]);
    let version = dataset.manifest.version;
    let (tracked, requests) = observe_scan_requests(&dataset);
    dataset.index_cache.clear().await;
    for detailed in [false, true, false] {
        requests.lock().unwrap().clear();
        let stats = tracked
            .index_scan_statistics(
                name,
                IndexScanStatisticsOptions::default().with_segment_stats(detailed),
            )
            .await
            .unwrap();
        assert_eq!(stats.dataset_version, version);
        assert_eq!(stats.metric_type, None);
        assert_eq!(stats.live_rows, Some(288));
        assert_eq!(stats.segments.len(), 2);
        let verifies_coverage = detailed && !stable_row_ids;
        for (uuid, fragment, rows) in [(full, 0, 256), (delta, 1, 32)] {
            let segment = stats.segments.iter().find(|s| s.uuid == uuid).unwrap();
            if detailed {
                assert_eq!(segment.ivf.as_ref().unwrap().partition_entry_counts, [rows]);
            } else {
                assert!(segment.ivf.is_none());
            }
            if verifies_coverage {
                assert_eq!(
                    segment.covered_fragment_ids,
                    Some([fragment].into_iter().collect())
                );
                assert_eq!(segment.covered_fragment_live_rows, Some(rows));
            } else {
                assert_eq!(segment.covered_fragment_ids, None);
                assert_eq!(segment.covered_fragment_live_rows, None);
                assert_eq!(segment.covered_fragment_deleted_rows, None);
            }
        }
        if verifies_coverage {
            let coverage = stats.coverage.unwrap();
            assert_eq!(coverage.covered_fragment_live_rows, Some(288));
            assert_eq!(coverage.uncovered_fragment_live_rows, Some(0));
            assert!(coverage.uncovered_fragment_ids.is_empty());
        } else {
            assert!(stats.coverage.is_none());
        }
        if !detailed {
            assert_only_manifest_requests(&tracked, &requests);
        }
    }

    let latest = Dataset::open(&temp.path_str()).await.unwrap();
    assert_eq!(latest.manifest.version, version);
    assert_eq!(raw_manifest_indices(&latest).await, original);
}

#[rstest]
#[case::derived_empty(false, false)]
#[case::withdrawn(true, false)]
#[case::unsupported(false, true)]
#[tokio::test]
async fn test_index_scan_statistics_tagged_empty_segment(
    #[case] withdrawn: bool,
    #[case] unsupported: bool,
) {
    let batch = arrow_array::record_batch!(("i", Int32, (0..12).collect::<Vec<_>>())).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let name = "i_idx";
    let mut segments = Vec::new();
    for (fragment, index_name) in [(0, name), (2, name), (2, "second")] {
        segments.push(
            dataset
                .create_index_builder(&["i"], IndexType::BTree, &params)
                .name(index_name.into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    if withdrawn {
        segments[0].fragment_bitmap = Some(RoaringBitmap::new());
    }
    if unsupported {
        segments[0].index_version = i32::MAX;
    }
    let first = segments[0].uuid;
    let sibling = segments[1].uuid;
    let (transition, mut destinations) = prepare_partition(&dataset, &[0, 1], 10).await;
    destinations.push(dataset.fragments()[2].clone());
    let fri = install(
        &mut dataset,
        InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec(),
        destinations,
        true,
    )
    .await;
    segments.push(fri);
    persist_fixture(&mut dataset, segments).await;
    let original = raw_manifest_indices(&dataset).await;
    let version = dataset.manifest().version;
    let (tracked, requests) = observe_scan_requests(&dataset);
    tracked.index_cache.clear().await;

    let defaults = IndexScanStatisticsOptions::default();
    let scalar_only = tracked
        .index_scan_statistics(name, defaults.with_scalar_stats(true))
        .await
        .unwrap();
    assert!(scalar_only.coverage.is_none());
    {
        let touched = requests.lock().unwrap();
        assert!(touched.iter().all(|(_, path)| {
            path == &tracked.manifest_location().path
                || matches!(
                    path.filename(),
                    Some("page_lookup.lance" | "page_data.lance")
                )
        }));
    }
    assert_eq!(
        scalar_only.index_entry_count.map(|entries| entries.count),
        (!unsupported).then_some(8)
    );
    tracked.table_view().to_table().index_cache().clear().await;
    requests.lock().unwrap().clear();
    let names = [name.to_owned(), "second".to_owned(), name.to_owned()];
    let batch = tracked
        .index_scan_statistics_many(
            &names,
            defaults.with_segment_stats(true).with_scalar_stats(true),
        )
        .await
        .unwrap();
    assert_eq!(
        requests
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, path)| path == &tracked.manifest_location().path)
            .count(),
        1,
    );
    for (expected, stats) in names.iter().zip(batch) {
        assert_eq!(&stats.index_name, expected);
        if expected == "second" {
            assert_eq!(stats.index_entry_count.unwrap().count, 4);
            assert_eq!(stats.coverage.unwrap().covered_fragment_live_rows, Some(4));
            continue;
        }
        let segment = stats
            .segments
            .iter()
            .find(|segment| segment.uuid == first)
            .unwrap();
        assert_eq!(
            segment.index_entry_count.map(|entries| entries.count),
            (!unsupported).then_some(4)
        );
        if !unsupported {
            assert!(segment.covered_fragment_ids.as_ref().unwrap().is_empty());
        }
    }

    for detailed in [false, true, false] {
        requests.lock().unwrap().clear();
        let stats = tracked
            .index_scan_statistics(
                name,
                IndexScanStatisticsOptions::default().with_segment_stats(detailed),
            )
            .await
            .unwrap();
        assert_eq!(stats.dataset_version, version);
        assert_eq!(stats.segments.len(), 2);
        let first_stats = stats.segments.iter().find(|s| s.uuid == first).unwrap();
        let sibling_stats = stats.segments.iter().find(|s| s.uuid == sibling).unwrap();
        assert!(first_stats.size_bytes.is_some());
        assert_eq!(first_stats.index_type.as_deref(), Some("BTree"));
        if detailed {
            let query = tracked.load_indices().await.unwrap();
            assert!(query.iter().all(|index| index.uuid != first));
            assert!(query.iter().any(|index| index.uuid == sibling));
            assert_eq!(
                sibling_stats.covered_fragment_ids,
                Some([2].into_iter().collect())
            );
            assert_eq!(sibling_stats.covered_fragment_live_rows, Some(4));
        } else {
            assert_only_manifest_requests(&tracked, &requests);
            assert!(sibling_stats.covered_fragment_ids.is_none());
        }
        if detailed && !unsupported {
            assert_eq!(first_stats.covered_fragment_ids, Some(RoaringBitmap::new()));
            assert_eq!(first_stats.covered_fragment_live_rows, Some(0));
            assert_eq!(first_stats.covered_fragment_deleted_rows, Some(0));
            let coverage = stats.coverage.unwrap();
            assert_eq!(coverage.covered_fragment_count, 1);
            assert_eq!(coverage.covered_fragment_live_rows, Some(4));
            assert_eq!(coverage.uncovered_fragment_live_rows, Some(8));
            assert_eq!(
                coverage.uncovered_fragment_ids,
                [10, 11].into_iter().collect()
            );
            assert_eq!(coverage.overlay_stale_row_slots, 0);
        } else {
            assert!(first_stats.covered_fragment_ids.is_none());
            assert!(first_stats.covered_fragment_live_rows.is_none());
            assert!(first_stats.covered_fragment_deleted_rows.is_none());
            assert!(stats.coverage.is_none());
        }

        let options = IndexScanStatisticsOptions::default().with_segment_stats(detailed);
        let query_uuids = |indices: Arc<Vec<IndexMetadata>>| {
            indices.iter().map(|index| index.uuid).collect::<Vec<_>>()
        };
        let query_before = query_uuids(tracked.load_indices().await.unwrap());
        tracked.table_view().to_table().index_cache().clear().await;
        requests.lock().unwrap().clear();
        let listed = tracked.list_index_scan_statistics(options).await.unwrap();
        if !detailed {
            assert_only_manifest_requests(&tracked, &requests);
        }
        let listed_names = listed
            .iter()
            .map(|stats| stats.index_name.clone())
            .collect::<Vec<_>>();
        assert_eq!(listed_names, [name, "second"]);
        assert!(
            listed_names
                .iter()
                .all(|index_name| index_name != lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
        );
        let named = tracked
            .index_scan_statistics_many(&listed_names, options)
            .await
            .unwrap();
        assert_eq!(listed.len(), named.len());
        let segment_coverage = |stats: &IndexScanStatistics| {
            stats
                .segments
                .iter()
                .map(|segment| (segment.uuid, segment.covered_fragment_ids.clone()))
                .collect::<Vec<_>>()
        };
        for (listed, named) in listed.iter().zip(&named) {
            assert_eq!(listed.index_name, named.index_name);
            assert_eq!(segment_coverage(listed), segment_coverage(named));
        }
        assert!(listed[0].segments.iter().any(|s| s.uuid == first));
        if detailed && !unsupported {
            let listed_first = listed[0].segments.iter().find(|s| s.uuid == first).unwrap();
            assert_eq!(
                listed_first.covered_fragment_ids,
                Some(RoaringBitmap::new())
            );
        }
        assert_eq!(
            query_uuids(tracked.load_indices().await.unwrap()),
            query_before
        );

        let mut latest = dataset.clone();
        latest.checkout_latest().await.unwrap();
        assert_eq!(latest.manifest().version, version);
        assert_eq!(raw_manifest_indices(&latest).await, original);
    }
}

#[tokio::test]
async fn test_index_scan_statistics_released_vector_marker() {
    let temp = copy_test_data_to_tmp("v0.27.1/pq_in_schema").unwrap();
    let dataset = DatasetBuilder::from_uri(temp.path_str())
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    let index = manifest_index(&dataset, "vec_idx").await;
    let (tracked, requests) = observe_scan_requests(&dataset);
    let options = IndexScanStatisticsOptions::default();
    dataset.index_cache.clear().await;
    for warm in [false, true] {
        if warm {
            assert_eq!(
                dataset.load_indices_by_name("vec_idx").await.unwrap()[0].uuid,
                index.uuid
            );
        }
        requests.lock().unwrap().clear();
        let stats = tracked
            .index_scan_statistics("vec_idx", options)
            .await
            .unwrap();
        assert_only_manifest_requests(&tracked, &requests);
        assert_eq!(
            stats.type_url.as_deref(),
            Some("/lance.table.VectorIndexDetails")
        );
        assert_eq!(stats.index_type.as_deref(), Some("Vector"));
        assert_eq!(stats.metric_type, None);
        assert_eq!(stats.details, None);
        assert_eq!(stats.segments[0].uuid, index.uuid);
        assert!(stats.segments[0].ivf.is_none());
        assert_eq!(
            stats.segments[0].covered_fragment_ids,
            index.fragment_bitmap
        );
    }
    let detailed = tracked
        .index_scan_statistics("vec_idx", options.with_segment_stats(true))
        .await
        .unwrap();
    assert_eq!(detailed.segments[0].uuid, index.uuid);
    let layout = detailed.segments[0].ivf.as_ref().unwrap();
    assert_eq!(layout.num_partitions, 1);
    assert_eq!(layout.indexed_vector_entries, 512);
    assert_eq!(layout.partition_entry_counts, [512]);
}

#[rstest]
#[case::translated(0)]
#[case::excluded(i32::MAX)]
#[tokio::test]
async fn test_index_scan_statistics_fragment_reuse(#[case] unsupported_version: i32) {
    let mut dataset = fixture().await;
    let (transition, mut destinations) = prepare_partition(&dataset, &[0], 10).await;
    destinations.push(dataset.fragments()[1].clone());
    install(
        &mut dataset,
        InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec(),
        destinations,
        true,
    )
    .await;
    let mut indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    let data_index = indices
        .iter_mut()
        .find(|index| index.name == "i_idx")
        .unwrap();
    assert!(data_index.fragment_bitmap.as_ref().unwrap().contains(1));
    if unsupported_version != 0 {
        data_index.index_version = unsupported_version;
    }
    persist_fixture(&mut dataset, indices).await;
    dataset.index_cache.clear().await;
    let (tracked, requests) = observe_scan_requests(&dataset);

    let default = IndexScanStatisticsOptions::default();
    let metadata_only = tracked
        .index_scan_statistics("i_idx", default)
        .await
        .unwrap();
    assert!(metadata_only.coverage.is_none());
    assert_eq!(metadata_only.segments[0].covered_fragment_ids, None);
    assert_only_manifest_requests(&tracked, &requests);
    let error = dataset
        .index_scan_statistics(FRAG_REUSE_INDEX_NAME, default)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }));
    assert!(error.to_string().contains(FRAG_REUSE_INDEX_NAME));

    let detailed = dataset
        .index_scan_statistics("i_idx", default.with_segment_stats(true))
        .await
        .unwrap();
    assert_eq!(detailed.segments[0].uuid, metadata_only.segments[0].uuid);
    assert!(detailed.segments[0].ivf.is_none());
    let query = dataset.derived_index_listing().await.unwrap();
    let query_segment = query.indices.iter().find(|index| index.name == "i_idx");
    if unsupported_version == 0 {
        let expected: RoaringBitmap = [1, 10, 11].into_iter().collect();
        assert_eq!(
            query_segment.unwrap().fragment_bitmap.as_ref(),
            Some(&expected)
        );
        assert_eq!(detailed.segments[0].covered_fragment_ids, Some(expected));
        let coverage = detailed.coverage.unwrap();
        assert_eq!(coverage.covered_fragment_count, 3);
        assert_eq!(coverage.covered_fragment_live_rows, Some(8));
        assert_eq!(coverage.uncovered_data_bytes, Some(0));
    } else {
        assert!(query_segment.is_none());
        assert!(detailed.coverage.is_none());
        assert!(detailed.segments[0].covered_fragment_ids.is_none());
    }
}

#[tokio::test]
async fn test_index_scan_statistics_partial_configuration_and_open_failure() {
    let batch = arrow_array::record_batch!(("id", Int32, Vec::<i32>::new())).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let field = dataset.schema().field("id").unwrap().id;
    let vector_segment = |name: &str, metric, target| IndexMetadata {
        uuid: Uuid::new_v4(),
        name: name.into(),
        fields: vec![field],
        covering_fields: vec![],
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(RoaringBitmap::new()),
        index_details: Some(Arc::new(vector_index_details(
            &VectorIndexParams::ivf_flat(1, metric),
            target,
        ))),
        index_version: IndexType::IvfFlat.version(),
        created_at: None,
        base_id: None,
        files: Some(vec![]),
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let first = vector_segment("mixed", DistanceType::L2, Some(512));
    let second = vector_segment("mixed", DistanceType::Cosine, Some(1024));
    let mut legacy = vector_segment("legacy", DistanceType::L2, None);
    legacy.index_details = Some(Arc::new(vector_index_details_default()));
    legacy.fragment_bitmap = None;
    let mut broken = vector_segment("broken", DistanceType::L2, None);
    let broken_uuid = broken.uuid;
    broken.files = Some(vec![IndexFile {
        path: INDEX_FILE_NAME.into(),
        size_bytes: 123,
        file_metadata_size_bytes: None,
    }]);
    persist_fixture(&mut dataset, vec![first, second, legacy, broken]).await;

    let options = IndexScanStatisticsOptions::default();
    let mixed = dataset
        .index_scan_statistics("mixed", options)
        .await
        .unwrap();
    assert_eq!(mixed.live_rows, Some(0));
    assert_eq!(mixed.fragment_count, 0);
    assert_eq!(mixed.total_data_bytes, Some(0));
    assert_eq!(mixed.total_index_bytes, None);
    assert_eq!(mixed.coverage.unwrap().covered_live_row_ratio, Some(0.0));
    assert_eq!(mixed.index_type.as_deref(), Some("IVF_FLAT"));
    assert_eq!(mixed.metric_type, None);
    assert_eq!(mixed.details, None);
    assert_eq!(
        mixed.segments[0].details.as_ref().unwrap()["target_partition_size"],
        512
    );
    assert_eq!(mixed.segments[1].metric_type, Some(DistanceType::Cosine));

    let legacy = dataset
        .index_scan_statistics("legacy", options)
        .await
        .unwrap();
    assert_eq!(legacy.metric_type, None);
    assert_eq!(legacy.details, None);
    assert!(legacy.coverage.is_none());

    let broken = dataset
        .index_scan_statistics("broken", options)
        .await
        .unwrap();
    assert_eq!(broken.total_index_bytes, Some(123));
    let error = dataset
        .index_scan_statistics("broken", options.with_segment_stats(true))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::Index { .. }));
    let error = error.to_string();
    assert!(error.contains("'broken'"));
    assert!(error.contains(&broken_uuid.to_string()));
}

#[rstest]
#[case::different(16_384)]
#[case::equal(64)]
#[tokio::test]
async fn test_index_scan_statistics_zonemap_settings(#[case] second_size: u64) {
    let mut dataset = fixture().await;
    let mut segments = Vec::new();
    let fragments = dataset.fragment_bitmap().iter().collect::<Vec<_>>();
    assert_eq!(fragments.len(), 2);
    for (fragment_id, rows_per_zone) in fragments.into_iter().zip([64, second_size]) {
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&json!({"rows_per_zone": rows_per_zone, "use_seeds": false}));
        let segment = dataset
            .create_index_builder(&["i"], IndexType::ZoneMap, &params)
            .name("zones".into())
            .fragments(vec![fragment_id])
            .execute_uncommitted()
            .await
            .unwrap();
        segments.push(segment);
    }
    let expected: HashMap<_, _> = segments
        .iter()
        .map(|s| s.uuid)
        .zip([64, second_size])
        .collect();
    dataset
        .commit_existing_index_segments("zones", "i", segments)
        .await
        .unwrap();
    let stats = dataset
        .index_scan_statistics("zones", IndexScanStatisticsOptions::default())
        .await
        .unwrap();
    assert_eq!(stats.index_type.as_deref(), Some("ZoneMap"));
    for segment in &stats.segments {
        let settings = segment.details.as_ref().unwrap();
        assert_eq!(settings["rows_per_zone"], expected[&segment.uuid]);
        assert_eq!(settings["use_seeds"], false);
        assert_eq!(settings["has_null_bitmap"], true);
    }
    if second_size == 64 {
        assert_eq!(stats.details, stats.segments[0].details);
    } else {
        assert_eq!(stats.details, None);
    }
}

#[tokio::test]
async fn test_index_scan_statistics_json_target_metadata() {
    let mut dataset = fixture().await;
    let prototype = manifest_index(&dataset, "i_idx").await;
    let zone = prost_types::Any::from_msg(&lance_index::pbold::ZoneMapIndexDetails {
        rows_per_zone: Some(64),
        use_seeds: Some(false),
        has_null_bitmap: None,
    })
    .unwrap();
    let foreign = prost_types::Any {
        type_url: "/foreign.ZoneMapIndexDetails".into(),
        value: zone.value.clone(),
    };
    let wrap = |target, version| JsonIndexDetails {
        path: "value".into(),
        target_details: target,
        target_index_version: version,
        ..Default::default()
    };
    let nested_foreign = prost_types::Any::from_msg(&wrap(Some(foreign), None)).unwrap();
    let segment = |name: &str, wrapper: JsonIndexDetails| IndexMetadata {
        uuid: Uuid::new_v4(),
        name: name.into(),
        index_details: Some(Arc::new(prost_types::Any::from_msg(&wrapper).unwrap())),
        index_version: 0,
        files: Some(vec![IndexFile {
            path: "zonemap.lance".into(),
            size_bytes: 123,
            file_metadata_size_bytes: None,
        }]),
        ..prototype.clone()
    };
    let unsupported = segment("unavailable", wrap(Some(nested_foreign), None));
    let too_new = segment("too_new", wrap(Some(zone.clone()), Some(u32::MAX)));
    let supported = segment(
        "supported",
        JsonIndexDetails {
            target_data_type: JsonTargetDataType::Int64 as i32,
            ..wrap(Some(zone), None)
        },
    );
    let missing = segment("missing_target", wrap(None, None));
    let mut malformed = segment("malformed", wrap(None, None));
    Arc::make_mut(malformed.index_details.as_mut().unwrap()).value = vec![0xff];
    persist_fixture(
        &mut dataset,
        vec![
            unsupported.clone(),
            too_new,
            supported,
            missing.clone(),
            malformed.clone(),
        ],
    )
    .await;
    dataset.index_cache.clear().await;
    let (tracked, requests) = observe_scan_requests(&dataset);
    for (warm, detail) in [(false, false), (true, false), (true, true)] {
        if warm {
            dataset.load_indices().await.unwrap();
        }
        let options = IndexScanStatisticsOptions::default().with_segment_stats(detail);
        for name in ["unavailable", "too_new"] {
            requests.lock().unwrap().clear();
            let stats = tracked.index_scan_statistics(name, options).await.unwrap();
            assert_eq!(stats.live_rows, Some(8));
            assert_eq!(stats.total_index_bytes, Some(123));
            assert_eq!(stats.index_type.as_deref(), Some("Json"));
            assert_eq!(stats.details, None);
            assert!(stats.coverage.is_none());
            assert_eq!(stats.segments[0].covered_fragment_ids, None);
            assert_eq!(stats.segments[0].details, None);
            if name == "unavailable" {
                assert_eq!(stats.segments[0].uuid, unsupported.uuid);
            }
            assert_only_manifest_requests(&tracked, &requests);
        }
        let stats = tracked
            .index_scan_statistics("supported", options)
            .await
            .unwrap();
        assert_eq!(
            stats.details.unwrap()["target_details"],
            json!({
                "rows_per_zone": 64, "use_seeds": false
            })
        );
        assert!(stats.coverage.is_some());
        requests.lock().unwrap().clear();
        let physical = tracked
            .index_scan_statistics("supported", options.with_scalar_stats(true))
            .await
            .unwrap();
        assert!(physical.segments[0].scalar.is_none());
        assert_only_manifest_requests(&tracked, &requests);
        for segment in [&missing, &malformed] {
            let error = tracked
                .index_scan_statistics(&segment.name, options)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::Index { .. }));
            assert!(error.to_string().contains(&segment.name));
            assert!(error.to_string().contains(&segment.uuid.to_string()));
        }
    }
}

#[tokio::test]
async fn test_index_scan_statistics_fts_registered_aliases() {
    let mut dataset = fixture().await;
    let prototype = manifest_index(&dataset, "i_idx").await;
    let payload = InvertedIndexDetails::default().encode_to_vec();
    let canonical = "/lance.table.InvertedIndexDetails";
    let historical = "/lance.index.pb.InvertedIndexDetails";
    let foreign = "/foreign.InvertedIndexDetails";
    let segment = |name: &str, type_url: &str| IndexMetadata {
        uuid: Uuid::new_v4(),
        name: name.into(),
        index_details: Some(Arc::new(prost_types::Any {
            type_url: type_url.into(),
            value: payload.clone(),
        })),
        index_version: 0,
        ..prototype.clone()
    };
    persist_fixture(
        &mut dataset,
        vec![
            segment("canonical", canonical),
            segment("historical", historical),
            segment("mixed", canonical),
            segment("mixed", historical),
            segment("foreign", foreign),
        ],
    )
    .await;
    let (tracked, requests) = observe_scan_requests(&dataset);
    let mut configurations = Vec::new();
    for (name, url) in [
        ("canonical", Some(canonical)),
        ("historical", Some(historical)),
        ("mixed", None),
        ("foreign", Some(foreign)),
    ] {
        requests.lock().unwrap().clear();
        let stats = tracked
            .index_scan_statistics(name, IndexScanStatisticsOptions::default())
            .await
            .unwrap();
        assert_only_manifest_requests(&tracked, &requests);
        assert_eq!(stats.type_url.as_deref(), url);
        if name == "foreign" {
            assert_eq!(stats.index_type, None);
            assert_eq!(stats.details, None);
            assert!(stats.coverage.is_none());
        } else {
            assert_eq!(stats.index_type.as_deref(), Some("Inverted"));
            configurations.push(stats.details.unwrap());
        }
    }
    assert_eq!(configurations[0], configurations[1]);
    assert_eq!(configurations[0], configurations[2]);
}

#[rstest]
#[case::canonical("/lance.table.InvertedIndexDetails", true)]
#[case::historical("/lance.index.pb.InvertedIndexDetails", true)]
#[case::mixed_case("/LANCE.TABLE.invertedindexdetails", true)]
#[case::mixed_case_historical("/LANCE.INDEX.PB.invertedindexdetails", true)]
#[case::foreign("/foreign.InvertedIndexDetails", false)]
#[tokio::test]
async fn test_index_scan_statistics_fts_search_identity(
    #[case] type_url: &str,
    #[case] indexed: bool,
) {
    let uri = TempStrDir::default();
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("text", Utf8, ["needle", "hay", "needle", "hay"])
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let name = "fts_idx";
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some(name.into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let mut segment = manifest_index(&dataset, name).await;
    let uuid = segment.uuid;
    Arc::make_mut(segment.index_details.as_mut().unwrap()).type_url = type_url.to_string();
    persist_fixture(&mut dataset, vec![segment]).await;

    let dataset = DatasetBuilder::from_uri(uri.as_str()).load().await.unwrap();
    let (tracked, requests) = observe_scan_requests(&dataset);
    for detailed in [false, true] {
        requests.lock().unwrap().clear();
        let stats = tracked
            .index_scan_statistics(
                name,
                IndexScanStatisticsOptions::default().with_segment_stats(detailed),
            )
            .await
            .unwrap();
        assert_only_manifest_requests(&tracked, &requests);
        assert_eq!(stats.type_url.as_deref(), Some(type_url));
        assert_eq!(stats.segments[0].uuid, uuid);
        assert_eq!(stats.coverage.is_some(), indexed);
        if let Some(coverage) = stats.coverage {
            assert_eq!(coverage.covered_fragment_live_rows, Some(4));
            assert_eq!(coverage.uncovered_fragment_live_rows, Some(0));
        }
    }
    for fast in [false, true] {
        let mut scan = dataset.scan();
        if fast {
            scan.fast_search();
        }
        let mut query = FullTextSearchQuery::new("needle".into());
        if !indexed {
            query = query.with_column("text".into()).unwrap();
        }
        scan.full_text_search(query).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        if indexed {
            assert!(
                plan.contains("MatchQuery") && !plan.contains("FlatMatchQuery"),
                "{plan}"
            );
        } else if fast {
            assert!(plan.contains("EmptyExec"), "{plan}");
        } else {
            assert!(plan.contains("FlatMatchQuery"), "{plan}");
        }
        let batch = scan.try_into_batch().await.unwrap();
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        if indexed || !fast {
            assert_eq!(ids, vec![0, 2]);
        } else {
            assert!(ids.is_empty());
        }
    }
}

#[tokio::test]
async fn test_index_scan_statistics_unsupported_vector_version() {
    let mut dataset = fixture().await;
    let mut segment = manifest_index(&dataset, "i_idx").await;
    let mut details = prost_types::Any::from_msg(&VectorIndexDetails {
        metric_type: VectorMetricType::Cosine.into(),
        ..Default::default()
    })
    .unwrap();
    // A future length-delimited compression arm is ignored by today's protobuf reader.
    details.value.extend([0x52, 0x00]);
    segment.index_details = Some(Arc::new(details));
    segment.index_version = i32::MAX;
    let uuid = segment.uuid;
    let original_size = segment.total_size_bytes();
    persist_fixture(&mut dataset, vec![segment]).await;
    let (tracked, requests) = observe_scan_requests(&dataset);
    for detail in [false, true] {
        requests.lock().unwrap().clear();
        let stats = tracked
            .index_scan_statistics(
                "i_idx",
                IndexScanStatisticsOptions::default().with_segment_stats(detail),
            )
            .await
            .unwrap();
        assert_eq!(stats.total_index_bytes, original_size);
        assert_eq!(stats.metric_type, Some(DistanceType::Cosine));
        assert_eq!(stats.index_type, None);
        assert_eq!(stats.details, None);
        assert!(stats.coverage.is_none());
        let segment = &stats.segments[0];
        assert_eq!(segment.uuid, uuid);
        assert_eq!(segment.metric_type, Some(DistanceType::Cosine));
        assert_eq!(segment.index_type, None);
        assert_eq!(segment.details, None);
        assert_eq!(segment.covered_fragment_ids, None);
        assert!(segment.ivf.is_none());
        assert_only_manifest_requests(&tracked, &requests);
    }
}

#[rstest]
#[case::hnsw("v0.11.0/legacy_hnsw_sq", false)]
#[case::missing_pq("v0.10.15/non_divisible_pq", true)]
#[tokio::test]
async fn test_index_scan_statistics_legacy_ivf(
    #[case] path: &str,
    #[case] remove_index_file: bool,
) {
    let temp = copy_test_data_to_tmp(path).unwrap();
    let dataset = Dataset::open(&temp.path_str()).await.unwrap();
    let segment = raw_manifest_indices(&dataset).await.pop().unwrap();
    if remove_index_file {
        std::fs::remove_file(
            temp.std_path()
                .join("_indices")
                .join(segment.uuid.to_string())
                .join(INDEX_FILE_NAME),
        )
        .unwrap();
    }
    let dataset = DatasetBuilder::from_uri(temp.path_str())
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    let (tracked, requests) = observe_scan_requests(&dataset);
    dataset.index_cache.clear().await;
    let options = IndexScanStatisticsOptions::default();
    for warm in [false, true] {
        if warm {
            dataset.load_indices().await.unwrap();
        }
        requests.lock().unwrap().clear();
        let stats = tracked
            .index_scan_statistics(&segment.name, options)
            .await
            .unwrap();
        assert_eq!(stats.segments[0].uuid, segment.uuid);
        assert!(stats.segments[0].ivf.is_none());
        assert_only_manifest_requests(&tracked, &requests);
    }
    let detail = dataset
        .index_scan_statistics(&segment.name, options.with_segment_stats(true))
        .await;
    if remove_index_file {
        let error = detail.unwrap_err();
        assert!(matches!(error, Error::Index { .. }));
        let message = error.to_string();
        assert!(message.contains(&segment.name));
        assert!(message.contains(&segment.uuid.to_string()));
        assert!(message.contains(INDEX_FILE_NAME));
    } else {
        let detailed = detail.unwrap();
        assert_eq!(detailed.segments[0].uuid, segment.uuid);
        let ivf = detailed.segments[0].ivf.as_ref().unwrap();
        assert_eq!(ivf.num_partitions, 2);
        assert_eq!(ivf.indexed_vector_entries, 256);
        assert_eq!(ivf.partition_entry_counts, [119, 137]);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 320);
    }
}

#[tokio::test]
async fn test_index_scan_statistics_json_target_agreement() {
    let mut dataset = fixture().await;
    let prototype = manifest_index(&dataset, "i_idx").await;
    let btree = prost_types::Any::from_msg(&BTreeIndexDetails::default()).unwrap();
    let bitmap =
        prost_types::Any::from_msg(&lance_index::pbold::BitmapIndexDetails::default()).unwrap();
    let wrapper = |target, version, target_type| {
        prost_types::Any::from_msg(&JsonIndexDetails {
            path: "value".into(),
            target_details: Some(target),
            target_data_type: target_type,
            target_index_version: version,
        })
        .unwrap()
    };
    let btree_legacy = wrapper(btree.clone(), None, JsonTargetDataType::Unspecified as i32);
    let btree_zero = wrapper(
        btree.clone(),
        Some(0),
        JsonTargetDataType::Unspecified as i32,
    );
    let bitmap_zero = wrapper(bitmap, Some(0), JsonTargetDataType::Unspecified as i32);
    let blocked = wrapper(
        btree.clone(),
        Some(0),
        JsonTargetDataType::LargeBinary as i32,
    );
    let nested = wrapper(blocked, None, JsonTargetDataType::Int64 as i32);
    let segment = |name: &str, details: prost_types::Any| IndexMetadata {
        uuid: Uuid::new_v4(),
        name: name.into(),
        index_details: Some(Arc::new(details)),
        index_version: 0,
        ..prototype.clone()
    };
    let mut empty = segment(
        "empty_sibling",
        wrapper(btree.clone(), Some(0), JsonTargetDataType::Utf8 as i32),
    );
    empty.fragment_bitmap = Some(RoaringBitmap::new());
    let empty_uuid = empty.uuid;
    persist_fixture(
        &mut dataset,
        vec![
            segment("target_family", btree_zero.clone()),
            segment("target_family", bitmap_zero),
            segment("target_version", btree_legacy),
            segment("target_version", btree_zero.clone()),
            segment("matching", btree_zero.clone()),
            segment("matching", btree_zero),
            segment("nested", nested),
            empty,
            segment(
                "empty_sibling",
                wrapper(btree, Some(0), JsonTargetDataType::Int64 as i32),
            ),
        ],
    )
    .await;

    for detailed in [false, true] {
        let options = IndexScanStatisticsOptions::default().with_segment_stats(detailed);
        let family = dataset
            .index_scan_statistics("target_family", options)
            .await
            .unwrap();
        assert_eq!(family.index_type.as_deref(), Some("Json"));
        assert_eq!(family.details, None);
        assert_eq!(
            family.segments[0].details.as_ref().unwrap()["target_index_type"],
            "BTree"
        );
        assert_eq!(
            family.segments[1].details.as_ref().unwrap()["target_index_type"],
            "Bitmap"
        );
        let version = dataset
            .index_scan_statistics("target_version", options)
            .await
            .unwrap();
        assert_eq!(version.details, None);
        assert!(
            version.segments[0]
                .details
                .as_ref()
                .unwrap()
                .get("target_index_version")
                .is_none()
        );
        assert_eq!(
            version.segments[1].details.as_ref().unwrap()["target_index_version"],
            0
        );
        let matching = dataset
            .index_scan_statistics("matching", options)
            .await
            .unwrap();
        assert_eq!(matching.details, matching.segments[0].details);
        assert_eq!(matching.details.unwrap()["target_index_version"], 0);
        let nested = dataset
            .index_scan_statistics("nested", options)
            .await
            .unwrap();
        assert!(nested.coverage.is_none());
        assert!(nested.segments[0].covered_fragment_ids.is_none());
        let details = nested.details.unwrap();
        assert_eq!(details["target_index_type"], "Json");
        assert_eq!(details["target_details"]["target_index_type"], "BTree");
        assert_eq!(
            details["target_details"]["target_data_type"],
            "large_binary"
        );
        let with_empty = dataset
            .index_scan_statistics("empty_sibling", options)
            .await
            .unwrap();
        let empty = with_empty
            .segments
            .iter()
            .find(|s| s.uuid == empty_uuid)
            .unwrap();
        assert_eq!(empty.covered_fragment_ids, Some(RoaringBitmap::new()));
        assert_eq!(
            with_empty.coverage.unwrap().covered_fragment_live_rows,
            Some(8)
        );
    }
}

#[tokio::test]
async fn test_index_scan_statistics_unsupported_scalar_version() {
    let mut dataset = fixture().await;
    let prototype = manifest_index(&dataset, "i_idx").await;
    let segment =
        |name: &str, fragment_id, version, posting_format_version, size_bytes| IndexMetadata {
            uuid: Uuid::new_v4(),
            name: name.into(),
            index_details: Some(Arc::new(
                prost_types::Any::from_msg(&InvertedIndexDetails {
                    posting_format_version: Some(posting_format_version),
                    ..Default::default()
                })
                .unwrap(),
            )),
            fragment_bitmap: Some([fragment_id].into_iter().collect()),
            index_version: version,
            files: Some(vec![IndexFile {
                path: "invert.lance".into(),
                size_bytes,
                file_metadata_size_bytes: None,
            }]),
            ..prototype.clone()
        };
    let supported = segment("future_fts", 0, 3, 3, 123);
    // 4 is `INVERTED_ROW_ADDR_DOMAIN_VERSION`, which this build supports, so
    // a segment from the future has to claim 5.
    let future = segment("future_fts", 1, 5, 4, 456);
    let future_decodable = segment("future_decodable", 1, 5, 3, 456);
    let mut malformed = segment("malformed_fts", 1, 3, 3, 456);
    Arc::make_mut(malformed.index_details.as_mut().unwrap()).value = vec![0xff];
    persist_fixture(
        &mut dataset,
        vec![
            supported.clone(),
            future.clone(),
            future_decodable,
            malformed.clone(),
        ],
    )
    .await;

    let (tracked, requests) = observe_scan_requests(&dataset);
    for (warm, detail) in [(false, false), (true, false), (true, true)] {
        if warm {
            dataset.load_indices().await.unwrap();
        }
        let options = IndexScanStatisticsOptions::default().with_segment_stats(detail);
        requests.lock().unwrap().clear();
        let stats = tracked
            .index_scan_statistics("future_fts", options)
            .await
            .unwrap();
        assert_only_manifest_requests(&tracked, &requests);
        assert_eq!(stats.live_rows, Some(8));
        assert_eq!(stats.total_index_bytes, Some(579));
        assert_eq!(stats.index_type.as_deref(), Some("Inverted"));
        assert!(stats.coverage.is_none());
        assert!(stats.details.is_none());
        assert_eq!(stats.segments[0].uuid, supported.uuid);
        assert!(stats.segments[0].details.is_some());
        assert_eq!(stats.segments[0].covered_fragment_live_rows, Some(4));
        assert_eq!(stats.segments[1].uuid, future.uuid);
        assert_eq!(stats.segments[1].index_version, 5);
        assert_eq!(stats.segments[1].size_bytes, Some(456));
        assert!(stats.segments[1].details.is_none());
        assert!(stats.segments[1].covered_fragment_ids.is_none());
        assert!(stats.segments.iter().all(|segment| segment.ivf.is_none()));
        let decodable = tracked
            .index_scan_statistics("future_decodable", options)
            .await
            .unwrap();
        assert_eq!(decodable.index_type.as_deref(), Some("Inverted"));
        assert!(decodable.details.is_none());
        let error = tracked
            .index_scan_statistics("malformed_fts", options)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Index { .. }));
        assert!(error.to_string().contains("malformed_fts"));
        assert!(error.to_string().contains(&malformed.uuid.to_string()));
    }
}

#[tokio::test]
async fn test_index_scan_statistics_vector_registered_aliases() {
    let tmp = tempfile::tempdir().unwrap();
    let mut dataset = small_vector_dataset(tmp.path(), 32).await;
    let params = VectorIndexParams::ivf_flat(2, DistanceType::Cosine);
    for name in ["cosine", "second"] {
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some(name.into()),
                &params,
                true,
            )
            .await
            .unwrap();
    }
    let original = manifest_index(&dataset, "cosine").await;
    let other = manifest_index(&dataset, "second").await;
    let first_batch = dataset
        .scan()
        .limit(Some(1), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let query = first_batch["vector"].as_fixed_size_list().value(0);

    let aliases = [
        "/lance.index.pb.VectorIndexDetails",
        "type.googleapis.com/lance.index.VectorIndexDetails",
        "/LaNcE.InDeX.Pb.vEcToRiNdExDeTaIlS",
        "/lance.index.pb.vectorindexdetails",
    ];
    let options = IndexScanStatisticsOptions::default();
    let mut expected_layout = None;
    let mut expected_config = None;
    let declare = |mut segment: IndexMetadata, url: &str| {
        Arc::make_mut(segment.index_details.as_mut().unwrap()).type_url = url.into();
        segment
    };
    for url in aliases {
        persist_fixture(&mut dataset, vec![declare(original.clone(), url)]).await;
        dataset.index_cache.clear().await;
        let (tracked, requests) = observe_scan_requests(&dataset);
        for warm in [false, true] {
            if warm {
                dataset.load_indices().await.unwrap();
            }
            requests.lock().unwrap().clear();
            let stats = tracked
                .index_scan_statistics("cosine", options)
                .await
                .unwrap();
            assert_only_manifest_requests(&tracked, &requests);
            assert_eq!(stats.metric_type, Some(DistanceType::Cosine));
            assert_eq!(stats.type_url.as_deref(), Some(url));
            assert_eq!(stats.index_type.as_deref(), Some("IVF_FLAT"));
            assert_eq!(stats.coverage.unwrap().covered_fragment_live_rows, Some(32));
            let details = stats.details.unwrap();
            assert_eq!(details["metric_type"], "COSINE");
            assert_eq!(
                &details,
                expected_config.get_or_insert_with(|| details.clone())
            );
        }
        requests.lock().unwrap().clear();
        let detailed = tracked
            .index_scan_statistics("cosine", options.with_segment_stats(true))
            .await
            .unwrap();
        let uuid = original.uuid.to_string();
        {
            let requests = requests.lock().unwrap();
            assert!(
                requests
                    .iter()
                    .any(|(_, path)| path.as_ref().contains(&uuid))
            );
            assert!(requests.iter().all(|(_, path)| {
                path == &tracked.manifest_location().path || path.as_ref().contains(&uuid)
            }));
        }
        let segment = &detailed.segments[0];
        assert_eq!(segment.uuid, original.uuid);
        let layout = segment.ivf.as_ref().unwrap();
        assert_eq!(layout.num_partitions, 2);
        assert_eq!(layout.indexed_vector_entries, 32);
        assert_eq!(
            &layout.partition_entry_counts,
            expected_layout.get_or_insert_with(|| layout.partition_entry_counts.clone())
        );
        let mut scan = dataset.scan();
        scan.nearest("vector", query.as_ref(), 1)
            .unwrap()
            .distance_metric(DistanceType::Cosine)
            .nprobes(2);
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ANNSubIndex") || plan.contains("ANNIvfPartition"),
            "{plan}"
        );
        let batch = scan.try_into_batch().await.unwrap();
        assert_eq!(
            batch["vector"].as_fixed_size_list().value(0).to_data(),
            query.to_data()
        );
    }

    let mixed = IndexMetadata {
        name: original.name.clone(),
        ..declare(other, aliases[1])
    };
    persist_fixture(&mut dataset, vec![original.clone(), mixed]).await;
    let stats = dataset
        .index_scan_statistics("cosine", options)
        .await
        .unwrap();
    assert_eq!(stats.type_url, None);
    assert_eq!(stats.details, expected_config);
    assert_eq!(stats.metric_type, Some(DistanceType::Cosine));

    let foreign = declare(original.clone(), "/foreign.VectorIndexDetails");
    persist_fixture(&mut dataset, vec![foreign]).await;
    let (tracked, requests) = observe_scan_requests(&dataset);
    for detailed in [false, true] {
        requests.lock().unwrap().clear();
        let stats = tracked
            .index_scan_statistics("cosine", options.with_segment_stats(detailed))
            .await
            .unwrap();
        assert_only_manifest_requests(&tracked, &requests);
        assert_eq!(stats.index_type, None);
        assert_eq!(stats.metric_type, None);
        assert!(stats.coverage.is_none());
        assert!(stats.segments[0].ivf.is_none());
    }

    let mut malformed = declare(original, aliases[3]);
    Arc::make_mut(malformed.index_details.as_mut().unwrap()).value = vec![0xff];
    let uuid = malformed.uuid;
    persist_fixture(&mut dataset, vec![malformed]).await;
    let error = dataset
        .index_scan_statistics("cosine", options)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::Index { .. }));
    let message = error.to_string();
    assert!(message.contains(&format!("snapshot {}", dataset.manifest().version)));
    assert!(message.contains("cosine"));
    assert!(message.contains(&uuid.to_string()));
}

#[tokio::test]
async fn test_index_scan_statistics_minhash_registered_identity() {
    let test_uri = TempStrDir::default();
    let query = "the quick brown fox jumps over the lazy dog";
    let batch = arrow_array::record_batch!(
        ("id", Int32, vec![0, 1]),
        (
            "text",
            Utf8,
            vec![query, "river banks flood after heavy rain"]
        )
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_uri,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let name = "text_minhash";
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
        .with_params(&json!({"num_hashes": 16, "num_bands": 4, "shingle_size": 2}));
    dataset
        .create_index(
            &["text"],
            IndexType::MinHashLsh,
            Some(name.into()),
            &params,
            false,
        )
        .await
        .unwrap();
    let original = manifest_index(&dataset, name).await;
    let canonical = original.index_details.as_ref().unwrap().type_url.clone();
    let alias = "/LaNcE.InDeX.Pb.mInHaShLsHiNdExDeTaIlS";
    let options = IndexScanStatisticsOptions::default();
    let mut expected = None;
    let declare = |url: &str| {
        let mut metadata = original.clone();
        Arc::make_mut(metadata.index_details.as_mut().unwrap()).type_url = url.into();
        metadata
    };
    for url in [canonical.as_str(), alias] {
        persist_fixture(&mut dataset, vec![declare(url)]).await;
        dataset.index_cache.clear().await;
        let (tracked, requests) = observe_scan_requests(&dataset);
        for (warm, detail) in [(false, false), (true, false), (true, true)] {
            if warm {
                dataset.load_indices().await.unwrap();
            }
            requests.lock().unwrap().clear();
            let stats = tracked
                .index_scan_statistics(name, options.with_segment_stats(detail))
                .await
                .unwrap();
            assert_only_manifest_requests(&tracked, &requests);
            assert_eq!(stats.type_url.as_deref(), Some(url));
            let details = stats.details.unwrap();
            assert_eq!(details["num_hashes"], 16);
            assert_eq!(&details, expected.get_or_insert_with(|| details.clone()));
            assert_eq!(stats.coverage.unwrap().covered_fragment_live_rows, Some(2));
            assert_eq!(stats.segments[0].uuid, original.uuid);
            assert_eq!(
                stats.segments[0].covered_fragment_ids,
                original.fragment_bitmap
            );
        }
        let mut scan = dataset.scan();
        scan.minhash_search(MinHashQuery::new(query, "text"))
            .unwrap();
        scan.limit(Some(1), None).unwrap();
        let result = scan.try_into_batch().await.unwrap();
        assert_eq!(result["id"].as_primitive::<Int32Type>().values(), &[0]);
    }

    let foreign = declare("/example.MinHashLshIndexDetails");
    let scan = dataset
        .index_scan_statistics(name, options.with_scalar_stats(true))
        .await
        .unwrap();
    let summary = scan.segments[0].scalar.as_ref().unwrap();
    assert_eq!(summary.num_hashes, Some(16));
    assert_eq!(summary.num_bands, Some(4));
    assert_eq!(summary.shingle_size, Some(2));
    assert_eq!(summary.num_signatures, Some(2));
    let count = scan.index_entry_count.unwrap();
    assert_eq!(
        count.unit,
        crate::index::IndexScanEntryUnit::MinHashSignature
    );
    assert_eq!(count.count, 2);
    persist_fixture(&mut dataset, vec![foreign]).await;
    for detail in [false, true] {
        let stats = dataset
            .index_scan_statistics(name, options.with_segment_stats(detail))
            .await
            .unwrap();
        assert!(stats.index_type.is_none());
        assert!(stats.details.is_none());
        assert!(stats.coverage.is_none());
        assert_eq!(stats.segments[0].uuid, original.uuid);
        assert!(stats.segments[0].covered_fragment_ids.is_none());
    }

    let mut malformed = declare(alias);
    Arc::make_mut(malformed.index_details.as_mut().unwrap()).value = vec![0xff];
    persist_fixture(&mut dataset, vec![malformed]).await;
    for detail in [false, true] {
        let error = dataset
            .index_scan_statistics(name, options.with_segment_stats(detail))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(name), "{error}");
        assert!(error.contains(&original.uuid.to_string()), "{error}");
    }
}

#[tokio::test]
async fn test_index_scan_statistics_commit_cache_matches_reopened_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = small_vector_dataset(dir.path(), 32).await;
    let params = VectorIndexParams::ivf_flat(1, DistanceType::L2);
    let names = ["materialized".to_owned(), "definition".to_owned()];
    let created_at = DateTime::from_timestamp(1_700_000_000, 123_456_789).unwrap();
    let stored_created_at = DateTime::from_timestamp_millis(created_at.timestamp_millis());
    let mut segments = Vec::with_capacity(names.len());
    for (name, train) in names.iter().zip([true, false]) {
        let mut segment = dataset
            .create_index_builder(&["vector"], IndexType::Vector, &params)
            .name(name.clone())
            .train(train)
            .execute_uncommitted()
            .await
            .unwrap();
        segment.created_at = Some(created_at);
        segments.push(segment);
    }
    let materialized_bytes = segments[0].total_size_bytes().unwrap();
    assert!(materialized_bytes > 0);
    assert_eq!(segments[1].files.as_ref().map(Vec::len), Some(0));
    let uuids = [segments[0].uuid, segments[1].uuid];
    let index_versions = [segments[0].index_version, segments[1].index_version];
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: segments,
            removed_indices: Vec::new(),
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();

    let version = dataset.version().version;
    let options = IndexScanStatisticsOptions::default();
    let (committed, requests) = observe_scan_requests(&dataset);
    let cached_batch = committed
        .index_scan_statistics_many(&names, options)
        .await
        .unwrap();
    let mut cached_singles = Vec::with_capacity(names.len());
    for name in &names {
        cached_singles.push(
            committed
                .index_scan_statistics(name, options)
                .await
                .unwrap(),
        );
    }
    assert!(requests.lock().unwrap().is_empty());

    let reopened = DatasetBuilder::from_uri(dataset.uri())
        .with_version(version)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    let reopened_batch = reopened
        .index_scan_statistics_many(&names, options)
        .await
        .unwrap();
    for (position, name) in names.iter().enumerate() {
        let reopened_single = reopened.index_scan_statistics(name, options).await.unwrap();
        let expected_bytes = (position == 0).then_some(materialized_bytes);
        for stats in [
            &cached_singles[position],
            &cached_batch[position],
            &reopened_single,
            &reopened_batch[position],
        ] {
            assert_eq!(stats.index_name, *name);
            assert_eq!(stats.dataset_version, version);
            assert_eq!(stats.total_index_bytes, expected_bytes);
            assert_eq!(stats.coverage, reopened_single.coverage);
            let [segment] = stats.segments.as_slice() else {
                panic!("expected one segment for {name}");
            };
            assert_eq!(segment.uuid, uuids[position]);
            assert_eq!(segment.index_version, index_versions[position]);
            assert_eq!(segment.created_at, stored_created_at);
            assert_eq!(segment.size_bytes, expected_bytes);
            assert_eq!(
                segment.covered_fragment_ids,
                reopened_single.segments[0].covered_fragment_ids
            );
            if position == 1 {
                assert_eq!(segment.covered_fragment_ids, Some(RoaringBitmap::new()));
                assert_eq!(stats.coverage.as_ref().unwrap().covered_fragment_count, 0);
            }
        }
    }
}

#[tokio::test]
async fn test_index_scan_statistics_batch_pinned_listing() {
    let dir = TempStrDir::default();
    let batch = arrow_array::record_batch!(("id", Int32, [0, 1, 2, 3])).unwrap();
    let mut latest = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    for name in ["first", "second"] {
        latest
            .create_index(&["id"], IndexType::BTree, Some(name.into()), &params, false)
            .await
            .unwrap();
    }
    let version = latest.version().version;
    latest.delete("id = 0").await.unwrap();
    let historic = latest.checkout_version(version).await.unwrap();
    let (historic, requests) = observe_scan_requests(&historic);
    historic.table_view().to_table().index_cache().clear().await;
    let options = IndexScanStatisticsOptions::default();
    let names = ["second".to_owned(), "first".to_owned(), "second".to_owned()];
    assert!(
        historic
            .index_scan_statistics_many(&[], options)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(requests.lock().unwrap().is_empty());
    let batch = historic
        .index_scan_statistics_many(&names, options)
        .await
        .unwrap();
    assert_only_manifest_requests(&historic, &requests);
    assert_eq!(requests.lock().unwrap().len(), 1);
    requests.lock().unwrap().clear();
    let warm = historic
        .index_scan_statistics_many(&names, options)
        .await
        .unwrap();
    assert!(requests.lock().unwrap().is_empty());
    for ((name, stats), warm_stats) in names.iter().zip(&batch).zip(&warm) {
        let single = historic.index_scan_statistics(name, options).await.unwrap();
        assert_eq!(stats.index_name, *name);
        assert_eq!(stats.dataset_version, version);
        assert_eq!(stats.live_rows, Some(4));
        assert_eq!(stats.segments[0].uuid, single.segments[0].uuid);
        assert_eq!(stats.segments[0].uuid, warm_stats.segments[0].uuid);
    }
    assert!(requests.lock().unwrap().is_empty());
    for name in ["second", "first"] {
        historic.table_view().to_table().index_cache().clear().await;
        historic.index_scan_statistics(name, options).await.unwrap();
    }
    assert_eq!(requests.lock().unwrap().len(), 2);

    historic.table_view().to_table().index_cache().clear().await;
    requests.lock().unwrap().clear();
    let listed = historic.list_index_scan_statistics(options).await.unwrap();
    assert_only_manifest_requests(&historic, &requests);
    assert_eq!(requests.lock().unwrap().len(), 1);
    let registered = ["first".to_owned(), "second".to_owned()];
    let named = historic
        .index_scan_statistics_many(&registered, options)
        .await
        .unwrap();
    assert_eq!(listed.len(), registered.len());
    for ((name, listed), named) in registered.iter().zip(&listed).zip(&named) {
        assert_eq!(listed.index_name, *name);
        assert_eq!(listed.index_name, named.index_name);
        assert_eq!(listed.segments[0].uuid, named.segments[0].uuid);
    }

    let missing = [
        "second".to_owned(),
        "missing_first".to_owned(),
        "missing_second".to_owned(),
    ];
    let error = historic
        .index_scan_statistics_many(&missing, options)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::IndexNotFound { .. }));
    assert!(error.to_string().contains("missing_first"));
}

#[tokio::test]
async fn test_list_index_scan_statistics_without_indices() {
    let batch = arrow_array::record_batch!(("id", Int32, [0, 1, 2, 3])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let options = IndexScanStatisticsOptions::default();
    assert!(
        dataset
            .list_index_scan_statistics(options)
            .await
            .unwrap()
            .is_empty()
    );
    let error = dataset
        .list_index_scan_statistics(options.with_partition_bytes(true))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
}

#[tokio::test]
async fn test_index_scan_statistics_resolves_clone_data_sizes_once() {
    let dir = TempStrDir::default();
    let clone_dir = TempStrDir::default();
    let batch = arrow_array::record_batch!(("id", Int32, [0, 1, 2, 3])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let mut segments = Vec::new();
    for name in ["first", "second"] {
        segments.push(
            dataset
                .create_index_builder(&["id"], IndexType::BTree, &params)
                .name(name.into())
                .fragments(vec![0])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    persist_fixture(&mut dataset, segments).await;
    let version = dataset.version().version;
    let mut cloned = dataset
        .shallow_clone(clone_dir.as_str(), version, None)
        .await
        .unwrap();
    let indices = raw_manifest_indices(&cloned).await;
    let manifest = Arc::make_mut(&mut cloned.manifest);
    let fragments = Arc::make_mut(&mut manifest.fragments);
    let mut duplicate = fragments[1].files[0].clone();
    let size_of_second = u64::from(duplicate.file_size_bytes.get().unwrap());
    duplicate.file_size_bytes = None.into();
    fragments[0].overlays.push(DataOverlayFile {
        data_file: duplicate,
        coverage: OverlayCoverage::Shared(Arc::new([0].into_iter().collect())),
        committed_version: manifest.version,
    });
    let missing = &mut fragments[0].files[0];
    assert!(missing.base_id.is_some());
    let size_of_first = u64::from(missing.file_size_bytes.get().unwrap());
    missing.file_size_bytes = None.into();
    let unresolved = missing.clone();
    persist_fixture(&mut cloned, indices.clone()).await;
    let (_, expected_path) = cloned
        .resolve_data_file_location(&unresolved)
        .await
        .unwrap();

    let heads = Arc::new(Mutex::new(Vec::new()));
    let mut policy = ProxyObjectStorePolicy::new();
    let recorded = heads.clone();
    policy.set_obj_meta_policy(
        "record head",
        Arc::new(move |method, metadata| {
            if method == "head" {
                recorded.lock().unwrap().push(metadata.location.clone());
            }
            Ok(metadata)
        }),
    );
    let tracked = cloned
        .with_object_store_wrappers([Arc::new(ScanStatisticsStore(Arc::new(Mutex::new(policy))))
            as Arc<dyn WrappingObjectStore>]);

    let defaults = IndexScanStatisticsOptions::default();
    let names = ["first".to_owned(), "second".to_owned(), "first".to_owned()];
    for resolve in [false, true, false] {
        let stats = tracked
            .index_scan_statistics_many(&names, defaults.with_data_file_size_resolution(resolve))
            .await
            .unwrap();
        for index in stats {
            let bytes = resolve.then_some(size_of_first + size_of_second);
            assert_eq!(index.total_data_bytes, bytes);
            let coverage = index.coverage.unwrap();
            assert_eq!(coverage.covered_data_bytes, bytes);
            assert_eq!(coverage.uncovered_data_bytes, Some(size_of_second));
        }
    }
    assert_eq!(heads.lock().unwrap().as_slice(), [expected_path]);

    let manifest = Arc::make_mut(&mut cloned.manifest);
    Arc::make_mut(&mut manifest.fragments)[0].files[0].path = "unreadable.lance".into();
    persist_fixture(&mut cloned, indices).await;
    let error = cloned
        .index_scan_statistics_many(&names, defaults.with_data_file_size_resolution(true))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::IO { .. }));
    let message = error.to_string();
    assert!(message.contains("unreadable.lance"), "{message}");
    assert!(
        message.contains(&format!("snapshot {}", cloned.version().version)),
        "{message}"
    );
}

#[tokio::test]
async fn test_index_scan_statistics_native_scalar_summaries() {
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        (
            "key",
            UInt64,
            [Some(u64::MAX - 2), None, Some(u64::MAX), Some(u64::MAX)]
        ),
        (
            "floats",
            Float64,
            [Some(-1.0), None, Some(f64::NAN), Some(4.0)]
        )
    )
    .unwrap();
    let dir = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for (field, name, kind) in [
        ("key", "btree", BuiltinIndexType::BTree),
        ("key", "bitmap", BuiltinIndexType::Bitmap),
        ("key", "bloom", BuiltinIndexType::BloomFilter),
        ("floats", "zones", BuiltinIndexType::ZoneMap),
    ] {
        let mut params = ScalarIndexParams::for_builtin(kind);
        if name == "btree" {
            params.params = Some(json!({"zone_size": 1}).to_string());
        } else if name == "bloom" {
            params.params = Some(json!({"number_of_items": 16, "probability": 0.02}).to_string());
        }
        dataset
            .create_index(
                &[field],
                IndexType::Scalar,
                Some(name.into()),
                &params,
                false,
            )
            .await
            .unwrap();
    }
    dataset.delete("id = 0").await.unwrap();
    let names = ["btree", "bitmap", "bloom", "zones"].map(str::to_owned);
    let defaults = IndexScanStatisticsOptions::default();
    let plain = dataset
        .index_scan_statistics("btree", defaults)
        .await
        .unwrap();
    assert!(plain.index_entry_count.is_none());
    assert!(plain.segments[0].scalar.is_none());
    let summaries = dataset
        .index_scan_statistics_many(&names, defaults.with_scalar_stats(true))
        .await
        .unwrap();
    let [btree, bitmap, bloom, zones] = summaries.as_slice() else {
        panic!("expected four summaries")
    };
    let scalar = |index: &IndexScanStatistics| index.segments[0].scalar.clone().unwrap();
    assert_eq!(
        btree.coverage.as_ref().unwrap().covered_fragment_live_rows,
        Some(3)
    );
    let entries = btree.index_entry_count.unwrap();
    assert_eq!(entries.count, 4);
    assert_eq!(entries.unit, crate::index::IndexScanEntryUnit::BTreeRow);
    assert_eq!(btree.segments[0].index_entry_count, Some(entries));
    assert_eq!(
        scalar(btree).min,
        Some(datafusion::scalar::ScalarValue::UInt64(Some(u64::MAX - 2)))
    );
    assert_eq!(
        scalar(btree).max,
        Some(datafusion::scalar::ScalarValue::UInt64(Some(u64::MAX)))
    );
    assert_eq!(scalar(btree).num_pages, Some(4));
    assert_eq!(scalar(bitmap).num_bitmaps, Some(3));
    assert!(bitmap.index_entry_count.is_none());
    assert_eq!(scalar(bloom).num_blocks, Some(2));
    assert_eq!(scalar(bloom).expected_items_per_block, Some(16));
    assert_eq!(scalar(bloom).target_false_positive_probability, Some(0.02));
    assert_eq!(scalar(zones).zone_count, Some(2));
    assert_eq!(scalar(zones).null_count, Some(1));
    assert_eq!(scalar(zones).nan_count, Some(1));
    assert_eq!(scalar(zones).min, None);
    assert_eq!(scalar(zones).max, None);
}

#[rstest]
#[case::definition(false, true, 0)]
#[case::empty_materialized(false, false, 0)]
#[case::null_only(true, false, 2)]
#[tokio::test]
async fn test_index_scan_statistics_btree_without_value_bounds(
    #[case] train: bool,
    #[case] is_definition_only: bool,
    #[case] stored_rows: u64,
) {
    let batch = arrow_array::record_batch!(("key", UInt64, vec![None::<u64>; 2])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let mut segment = dataset
        .create_index_builder(&["key"], IndexType::BTree, &params)
        .name("i".into())
        .train(train)
        .execute_uncommitted()
        .await
        .unwrap();
    if is_definition_only {
        segment.uuid = Uuid::new_v4();
        segment.files = None;
        segment.fragment_bitmap = Some(RoaringBitmap::new());
    }
    persist_fixture(&mut dataset, vec![segment]).await;
    let stats = dataset
        .index_scan_statistics(
            "i",
            IndexScanStatisticsOptions::default().with_scalar_stats(true),
        )
        .await
        .unwrap();
    assert_eq!(stats.index_entry_count.unwrap().count, stored_rows);
    if is_definition_only {
        assert!(stats.segments[0].scalar.is_none());
    } else {
        let scalar = stats.segments[0].scalar.as_ref().unwrap();
        assert_eq!(scalar.num_pages, Some(u64::from(train)));
        assert_eq!(scalar.min, None);
        assert_eq!(scalar.max, None);
    }
}

#[tokio::test]
async fn test_index_term_statistics_unknown_contributor_and_invalid_family() {
    let dir = TempStrDir::default();
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("text", Utf8, ["alpha alpha", "beta", "alpha", "gamma"])
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("scalar".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let terms = ["alpha".to_owned(), "absent".to_owned()];
    let error = dataset
        .index_term_statistics("scalar", &terms)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(
        error
            .to_string()
            .contains("expected a native full-text index")
    );

    let mut segments = raw_manifest_indices(&dataset).await;
    let (transition, destinations) = prepare_partition(&dataset, &[0], 10).await;
    let fri = install(
        &mut dataset,
        InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec(),
        destinations,
        true,
    )
    .await;
    segments.push(fri);
    persist_fixture(&mut dataset, segments).await;
    let cold = DatasetBuilder::from_uri(dir.as_str())
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    let (tracked, requests) = observe_scan_requests(&cold);
    let options = IndexScanStatisticsOptions::default().with_fts_stats(true);
    let fts_stats = tracked.index_scan_statistics("fts", options).await.unwrap();
    assert!(fts_stats.coverage.is_none());
    assert_eq!(fts_stats.index_entry_count.unwrap().count, 4);
    {
        let touched = requests.lock().unwrap();
        assert!(
            touched
                .iter()
                .any(|(_, path)| path.filename() == Some("metadata.lance"))
        );
        assert!(
            !touched
                .iter()
                .any(|(_, path)| path.filename() == Some("details.binpb"))
        );
    }

    let mut segments = raw_manifest_indices(&dataset).await;
    let mut unsupported = segments
        .iter()
        .find(|index| index.name == "fts")
        .unwrap()
        .clone();
    unsupported.index_version = i32::MAX;
    unsupported.uuid = Uuid::new_v4();
    segments.push(unsupported);
    persist_fixture(&mut dataset, segments).await;
    let results = dataset.index_term_statistics("fts", &terms).await.unwrap();
    assert_eq!(
        results
            .iter()
            .map(|stats| stats.document_frequency)
            .collect::<Vec<_>>(),
        [None, None]
    );
    let corpus = dataset
        .index_scan_statistics(
            "fts",
            IndexScanStatisticsOptions::default().with_fts_stats(true),
        )
        .await
        .unwrap();
    assert!(corpus.index_entry_count.is_none());
    assert_eq!(
        corpus.segments[0].fts.as_ref().unwrap().num_documents,
        Some(4)
    );
    assert!(corpus.segments[1].fts.is_none());
}

#[tokio::test]
async fn test_index_scan_statistics_hnsw_metadata_only() {
    let dir = TempStrDir::default();
    let mut values = [1.0_f32, 0.0].repeat(32);
    values.extend([0.0, 1.0]);
    let vectors = FixedSizeListArray::try_new_from_values(Float32Array::from(values), 2).unwrap();
    let batch = RecordBatch::try_from_iter([("vector", Arc::new(vectors) as _)]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 16,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0]),
            2,
        )
        .unwrap(),
    );
    let params = VectorIndexParams::ivf_hnsw(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(3, centroids).unwrap(),
        HnswBuildParams::default().num_edges(4).ef_construction(16),
    );
    dataset
        .create_index(&["vector"], IndexType::IvfHnswFlat, None, &params, false)
        .await
        .unwrap();
    let (tracked, requests) = observe_scan_requests(&dataset);
    let options = IndexScanStatisticsOptions::default();
    let default = tracked
        .index_scan_statistics("vector_idx", options)
        .await
        .unwrap();
    assert!(default.segments[0].hnsw.is_none());
    assert_only_manifest_requests(&tracked, &requests);
    requests.lock().unwrap().clear();

    let options = options.with_hnsw_stats(true);
    let stats = tracked
        .index_scan_statistics("vector_idx", options)
        .await
        .unwrap();
    let segment = &stats.segments[0];
    assert!(segment.ivf.is_none());
    assert_eq!(
        segment.covered_fragment_ids,
        default.segments[0].covered_fragment_ids
    );
    let partitions = &segment.hnsw.as_ref().unwrap().partitions;
    assert_eq!(partitions.keys().copied().collect::<Vec<_>>(), [0, 1, 2]);
    assert_eq!(
        partitions
            .values()
            .map(|part| part.num_nodes)
            .collect::<Vec<_>>(),
        [32, 1, 0]
    );
    assert!(partitions[&0].num_levels > 1);
    assert_eq!(
        partitions[&0].max_level,
        Some(partitions[&0].num_levels - 1)
    );
    assert_eq!(partitions[&2].num_levels, 0);
    assert_eq!(partitions[&2].max_level, None);
    {
        let touched = requests.lock().unwrap();
        assert!(
            touched
                .iter()
                .any(|(_, path)| path.filename() == Some("index.idx"))
        );
        assert!(
            touched.iter().all(|(method, path)| {
                matches!(method.as_str(), "get_opts" | "get_ranges")
                    && (path == &tracked.manifest_location().path
                        || path.filename() == Some("index.idx"))
            }),
            "{touched:?}"
        );
    }
    let detailed = tracked
        .index_scan_statistics("vector_idx", options.with_segment_stats(true))
        .await
        .unwrap();
    assert_eq!(
        detailed.segments[0]
            .ivf
            .as_ref()
            .unwrap()
            .partition_entry_counts,
        [32, 1, 0]
    );
    assert_eq!(
        detailed.segments[0].hnsw.as_ref().unwrap().partitions[&0].num_nodes,
        32
    );
}

#[rstest]
#[case::v2_1(LanceFileVersion::V2_1)]
#[case::v2_2(LanceFileVersion::V2_2)]
#[case::v2_3(LanceFileVersion::V2_3)]
#[tokio::test]
async fn test_index_scan_statistics_ivf_partition_bytes(#[case] version: LanceFileVersion) {
    let dir = TempStrDir::default();
    let values = (1..=16).flat_map(|i| [i as f32, 0.0]).collect::<Vec<_>>();
    let vectors = FixedSizeListArray::try_new_from_values(Float32Array::from(values), 2).unwrap();
    let batch = RecordBatch::try_from_iter([("vector", Arc::new(vectors) as _)]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(version),
            max_rows_per_file: 8,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let centroids = Arc::new(
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0, 0.0, 0.0, 1.0]), 2)
            .unwrap(),
    );
    let params = VectorIndexParams::ivf_hnsw(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(2, centroids).unwrap(),
        HnswBuildParams::default().num_edges(4).ef_construction(16),
    );
    dataset
        .create_index(&["vector"], IndexType::IvfHnswFlat, None, &params, false)
        .await
        .unwrap();

    let defaults = IndexScanStatisticsOptions::default();
    let (tracked, requests) = observe_scan_requests(&dataset);
    let unsupported_options = defaults.with_partition_bytes(true);
    let error = tracked
        .index_scan_statistics("vector_idx", unsupported_options)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("requires include_segment_stats"));
    let error = tracked
        .index_scan_statistics_many(&[], unsupported_options)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(requests.lock().unwrap().is_empty());

    let segment_stats = defaults.with_segment_stats(true);
    let mut baseline_requests = Vec::new();
    let mut measured_bytes = Vec::new();
    for include_bytes in [false, true] {
        let cold = DatasetBuilder::from_uri(dataset.uri())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        let (tracked, requests) = observe_scan_requests(&cold);
        let stats = tracked
            .index_scan_statistics_many(
                &["vector_idx".to_owned(), "vector_idx".to_owned()],
                segment_stats.with_partition_bytes(include_bytes),
            )
            .await
            .unwrap();
        let mut requests = requests.lock().unwrap().clone();
        requests.sort_unstable();
        for result in &stats {
            let ivf = result.segments[0].ivf.as_ref().unwrap();
            assert_eq!(ivf.partition_entry_counts, [16, 0]);
            assert_eq!(ivf.partition_bytes.is_some(), include_bytes);
        }
        if include_bytes {
            assert_eq!(requests, baseline_requests);
            measured_bytes = stats[0].segments[0]
                .ivf
                .as_ref()
                .unwrap()
                .partition_bytes
                .clone()
                .unwrap();
        } else {
            assert!(
                requests
                    .iter()
                    .any(|(_, path)| path.filename() == Some(INDEX_FILE_NAME))
            );
            assert!(
                requests
                    .iter()
                    .any(|(_, path)| path.filename() == Some(INDEX_AUXILIARY_FILE_NAME))
            );
            baseline_requests = requests;
        }
    }

    // Both files' page buffers belong to the populated partition. The file
    // reader's column totals exclude schema, alignment and global metadata.
    let indices = raw_manifest_indices(&dataset).await;
    let store = dataset.object_store_for_index(&indices[0]).await.unwrap();
    let index_dir = dataset
        .indice_files_dir(&indices[0])
        .unwrap()
        .join(indices[0].uuid.to_string());
    let mut expected = 0;
    for file in [INDEX_FILE_NAME, INDEX_AUXILIARY_FILE_NAME] {
        let reader = dataset
            .open_vector_index_metadata_reader(
                &store,
                &index_dir.clone().join(file),
                &HashMap::new(),
            )
            .await
            .unwrap();
        let bytes = reader
            .file_statistics()
            .columns
            .iter()
            .map(|column| column.size_bytes)
            .sum::<u64>();
        assert!(bytes > 0, "expected payload in {file}");
        expected += bytes;
    }
    assert_eq!(measured_bytes, [expected, 0]);
}

#[rstest]
#[case::v0_18_2("v0.18.2/ivf_hnsw_pq")]
#[case::v0_24_1("v0.24.1/ivf_hnsw_pq")]
#[tokio::test]
async fn test_index_scan_statistics_hnsw_historical_offsets(#[case] fixture: &str) {
    let temp = copy_test_data_to_tmp(fixture).unwrap();
    let mut dataset = Dataset::open(&temp.path_str()).await.unwrap();
    let original = raw_manifest_indices(&dataset).await;
    assert_eq!(original.len(), 1);
    let uuid = original[0].uuid;
    let row = dataset.take(&[0], dataset.schema().clone()).await.unwrap();
    let centroid = row["vector"].as_fixed_size_list().clone();
    let schema = row.schema();
    dataset
        .append(RecordBatchIterator::new([Ok(row)], schema), None)
        .await
        .unwrap();

    let defaults = IndexScanStatisticsOptions::default();
    for detailed in [false, true] {
        let options = defaults.with_segment_stats(detailed);
        let baseline = dataset
            .index_scan_statistics("vector_idx", options)
            .await
            .unwrap();
        let stats = dataset
            .index_scan_statistics("vector_idx", options.with_hnsw_stats(true))
            .await
            .unwrap();
        assert_eq!(stats.segments.len(), 1);
        let segment = &stats.segments[0];
        let baseline_segment = &baseline.segments[0];
        assert_eq!(segment.uuid, uuid);
        assert_eq!(segment.index_type.as_deref(), Some("IVF_HNSW_PQ"));
        assert!(segment.hnsw.is_none());
        assert!(baseline.coverage.is_some());
        assert_eq!(stats.coverage, baseline.coverage);
        assert_eq!(
            segment.covered_fragment_ids,
            baseline_segment.covered_fragment_ids
        );
        assert_eq!(
            segment.index_entry_count,
            baseline_segment.index_entry_count
        );
        assert_eq!(segment.ivf.is_some(), detailed);
        assert_eq!(
            segment.ivf.as_ref().map(|ivf| &ivf.partition_entry_counts),
            baseline_segment
                .ivf
                .as_ref()
                .map(|ivf| &ivf.partition_entry_counts)
        );
    }

    let params = VectorIndexParams::ivf_hnsw(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(1, Arc::new(centroid)).unwrap(),
        HnswBuildParams::default().num_edges(4).ef_construction(16),
    );
    dataset
        .create_index(
            &["vector"],
            IndexType::IvfHnswFlat,
            Some("current_idx".to_owned()),
            &params,
            false,
        )
        .await
        .unwrap();
    let batch = dataset
        .index_scan_statistics_many(
            &["vector_idx".to_owned(), "current_idx".to_owned()],
            defaults.with_hnsw_stats(true),
        )
        .await
        .unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].index_name, "vector_idx");
    assert_eq!(batch[0].segments[0].uuid, uuid);
    assert!(batch[0].segments[0].hnsw.is_none());
    assert_eq!(batch[1].index_name, "current_idx");
    let partitions = &batch[1].segments[0].hnsw.as_ref().unwrap().partitions;
    assert_eq!(partitions.len(), 1);
    assert_eq!(
        partitions[&0].num_nodes,
        dataset.count_rows(None).await.unwrap() as u64
    );
}

#[tokio::test]
async fn test_index_scan_statistics_keyed_postings_across_segments() {
    let labels = arrow_array::ListArray::from_iter_primitive::<Int32Type, _, _>([
        Some(vec![Some(7), Some(7), None]),
        Some(vec![]),
        None,
        Some(vec![Some(7)]),
        Some(vec![None]),
        Some(vec![Some(9)]),
    ]);
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from_iter_values(0..6)) as _),
        ("labels", Arc::new(labels) as _),
        (
            "text",
            Arc::new(StringArray::from(vec![
                Some("abc abc"),
                Some(""),
                None,
                Some("abc"),
                Some("xyz"),
                Some(""),
            ])) as _,
        ),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut segments = Vec::new();
    for (column, index_type, params) in [
        (
            "labels",
            IndexType::LabelList,
            ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList),
        ),
        (
            "text",
            IndexType::NGram,
            ScalarIndexParams::for_builtin(BuiltinIndexType::NGram),
        ),
    ] {
        for fragment in [0, 1] {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &[column], index_type, &params)
                    .fragments(vec![fragment])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
    }
    let mut definition = segments[0].clone();
    definition.uuid = Uuid::new_v4();
    definition.fragment_bitmap = Some(RoaringBitmap::new());
    definition.files = Some(Vec::new());
    segments.push(definition);
    persist_fixture(&mut dataset, segments.clone()).await;
    let (tracked, requests) = observe_scan_requests(&dataset);
    let options = IndexScanStatisticsOptions::default();
    let names = ["labels_idx".to_owned(), "text_idx".to_owned()];
    let default = tracked
        .index_scan_statistics_many(&names, options)
        .await
        .unwrap();
    assert!(default.iter().all(|index| {
        index
            .segments
            .iter()
            .all(|segment| segment.scalar.is_none())
    }));
    assert_only_manifest_requests(&tracked, &requests);
    let bulk = tracked
        .index_scan_statistics_many(&names, options.with_scalar_stats(true))
        .await
        .unwrap();
    assert_eq!(
        bulk[0].segments[0].scalar.as_ref().unwrap().num_labels,
        Some(1)
    );
    assert_eq!(
        bulk[0].segments[1].scalar.as_ref().unwrap().num_labels,
        Some(2)
    );
    assert_eq!(bulk[0].segments[2].index_entry_count.unwrap().count, 0);
    assert_eq!(
        bulk[1]
            .segments
            .iter()
            .map(|segment| segment.scalar.as_ref().unwrap().num_ngrams)
            .collect::<Vec<_>>(),
        [Some(1), Some(2)]
    );
    assert!(bulk.iter().all(|index| index.index_entry_count.is_none()));

    let labels = [7, 8, 7].map(datafusion::scalar::ScalarValue::from);
    let hit = tracked
        .index_label_statistics("labels_idx", &labels)
        .await
        .unwrap();
    assert_eq!(
        hit.iter().map(|key| key.row_count).collect::<Vec<_>>(),
        [Some(2), Some(0), Some(2)]
    );
    let tokens = ["abc".to_owned(), "000".to_owned(), "abc".to_owned()];
    let hit = tracked
        .index_ngram_statistics("text_idx", &tokens)
        .await
        .unwrap();
    assert_eq!(
        hit.iter()
            .map(|key| key.document_frequency)
            .collect::<Vec<_>>(),
        [Some(2), Some(0), Some(2)]
    );
    let expected_bytes = [
        0,
        u64::from(lance_core::utils::address::RowAddress::first_row(1)),
    ]
    .into_iter()
    .map(|row| roaring::RoaringTreemap::from_iter([row]).serialized_size() as u64)
    .sum();
    assert_eq!(hit[0].serialized_posting_bytes, Some(expected_bytes));
    assert_eq!(hit[1].serialized_posting_bytes, Some(0));
    assert_eq!(
        hit[0].serialized_posting_bytes,
        hit[2].serialized_posting_bytes
    );

    let (transition, mut destinations) = prepare_partition(&dataset, &[0], 10).await;
    destinations.push(dataset.fragments()[1].clone());
    let fri = install(
        &mut dataset,
        InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec(),
        destinations,
        true,
    )
    .await;
    segments.push(fri);
    persist_fixture(&mut dataset, segments.clone()).await;
    let original = dataset
        .index_ngram_statistics("text_idx", &tokens)
        .await
        .unwrap();
    assert_eq!(original[0].document_frequency, Some(2));
    assert_eq!(original[0].serialized_posting_bytes, Some(expected_bytes));

    segments[1].index_version = i32::MAX;
    persist_fixture(&mut dataset, segments).await;
    let unavailable = dataset
        .index_label_statistics("labels_idx", &labels)
        .await
        .unwrap();
    assert!(
        unavailable
            .iter()
            .all(|key| key.row_count.is_none() && key.serialized_bitmap_bytes.is_none())
    );
}

#[cfg(not(feature = "geo"))]
#[tokio::test]
async fn test_index_scan_statistics_rtree_without_geo() {
    let mut dataset = fixture().await;
    let mut segment = manifest_index(&dataset, "i_idx").await;
    segment.index_details = Some(Arc::new(
        prost_types::Any::from_msg(&lance_index::pb::RTreeIndexDetails::default()).unwrap(),
    ));
    segment.files = Some(vec![IndexFile {
        path: "page_data.lance".into(),
        size_bytes: 64,
        file_metadata_size_bytes: None,
    }]);
    persist_fixture(&mut dataset, vec![segment]).await;
    let (tracked, requests) = observe_scan_requests(&dataset);
    let stats = tracked
        .index_scan_statistics(
            "i_idx",
            IndexScanStatisticsOptions::default().with_scalar_stats(true),
        )
        .await
        .unwrap();
    assert!(stats.segments[0].scalar.is_none());
    assert!(stats.index_entry_count.is_none());
    assert_only_manifest_requests(&tracked, &requests);
}
