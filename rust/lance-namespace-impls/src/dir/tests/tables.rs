// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

use std::collections::HashSet;

use arrow::array::{AsArray, FixedSizeListArray, Float32Array, Int32Array};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{DataType, Field, Int32Type, Schema as ArrowSchema};
use arrow::record_batch::RecordBatch;
use lance_io::storage::StorageProvider;

mod table_stats;
mod transaction_lookup;

#[tokio::test]
async fn test_create_table() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    // Create test IPC data
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);

    let mut request = CreateTableRequest::new();
    request.id = Some(vec!["test_table".to_string()]);

    let response = namespace
        .create_table(request, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    assert!(response.location.is_some());
    assert!(response.location.unwrap().ends_with("test_table.lance"));
    assert_eq!(response.version, Some(1));
}

#[tokio::test]
async fn test_create_table_without_data() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    let mut request = CreateTableRequest::new();
    request.id = Some(vec!["test_table".to_string()]);

    let result = namespace.create_table(request, bytes::Bytes::new()).await;
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("Arrow IPC stream) is required")
    );
}

/// A stream that holds a schema and no batches creates an empty table.
#[rstest]
#[case::directory_only(false, vec!["t"])]
#[case::manifest_root(true, vec!["t"])]
#[case::manifest_child(true, vec!["n", "t"])]
#[tokio::test]
async fn test_create_table_from_stream_without_batches(
    #[case] manifest_enabled: bool,
    #[case] id: Vec<&str>,
    #[values(false, true)] overwrite: bool,
) {
    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .manifest_enabled(manifest_enabled)
        .build()
        .await
        .unwrap();
    let id: Vec<String> = id.into_iter().map(String::from).collect();
    if id.len() > 1 {
        let mut request = CreateNamespaceRequest::new();
        request.id = Some(id[..id.len() - 1].to_vec());
        namespace.create_namespace(request).await.unwrap();
    }

    let mut request = CreateTableRequest::new();
    request.id = Some(id);
    if overwrite {
        namespace
            .create_table(
                request.clone(),
                Bytes::from(create_non_empty_test_ipc_data()),
            )
            .await
            .unwrap();
        request.mode = Some("overwrite".to_string());
    }

    let schema = Arc::new(convert_json_arrow_schema(&create_test_schema()).unwrap());
    let ipc_data = create_ipc_data_from_batches(schema.clone(), vec![]);
    let response = namespace
        .create_table(request, Bytes::from(ipc_data))
        .await
        .unwrap();

    let dataset = Dataset::open(&response.location.unwrap()).await.unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 0);
    assert_eq!(
        &arrow_schema::Schema::from(dataset.schema()),
        schema.as_ref()
    );
}

#[tokio::test]
async fn test_create_table_with_invalid_id() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    // Create test IPC data
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);

    // Test with empty ID
    let mut request = CreateTableRequest::new();
    request.id = Some(vec![]);

    let result = namespace
        .create_table(request, bytes::Bytes::from(ipc_data.clone()))
        .await;
    assert!(result.is_err());

    // Test with multi-level ID - should now work with manifest enabled
    // First create the parent namespace
    let mut create_ns_req = CreateNamespaceRequest::new();
    create_ns_req.id = Some(vec!["test_namespace".to_string()]);
    namespace.create_namespace(create_ns_req).await.unwrap();

    // Now create table in the namespace
    let mut request = CreateTableRequest::new();
    request.id = Some(vec!["test_namespace".to_string(), "table".to_string()]);

    let result = namespace
        .create_table(request, bytes::Bytes::from(ipc_data))
        .await;
    // Should succeed with manifest enabled
    assert!(
        result.is_ok(),
        "Multi-level table IDs should work with manifest enabled"
    );
}

#[tokio::test]
async fn test_list_tables() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    // Initially, no tables
    let mut request = ListTablesRequest::new();
    request.id = Some(vec![]);
    let response = namespace.list_tables(request).await.unwrap();
    assert_eq!(response.tables.len(), 0);

    // Create test IPC data
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);

    // Create a table
    let mut create_request = CreateTableRequest::new();
    create_request.id = Some(vec!["table1".to_string()]);
    namespace
        .create_table(create_request, bytes::Bytes::from(ipc_data.clone()))
        .await
        .unwrap();

    // Create another table
    let mut create_request = CreateTableRequest::new();
    create_request.id = Some(vec!["table2".to_string()]);
    namespace
        .create_table(create_request, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // List tables should return both
    let mut request = ListTablesRequest::new();
    request.id = Some(vec![]);
    let response = namespace.list_tables(request).await.unwrap();
    let tables = response.tables;
    assert_eq!(tables.len(), 2);
    assert!(tables.contains(&"table1".to_string()));
    assert!(tables.contains(&"table2".to_string()));
}

#[tokio::test]
async fn test_list_tables_pagination() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);

    for name in ["alpha", "bravo", "charlie"] {
        let mut req = CreateTableRequest::new();
        req.id = Some(vec![name.to_string()]);
        namespace
            .create_table(req, bytes::Bytes::from(ipc_data.clone()))
            .await
            .unwrap();
    }

    // First page: limit=2, no page_token
    let first_page = namespace
        .list_tables(ListTablesRequest {
            id: Some(vec![]),
            limit: Some(2),
            ..Default::default()
        })
        .await
        .unwrap();

    assert_eq!(first_page.tables, vec!["alpha", "bravo"]);
    assert_eq!(first_page.page_token.as_deref(), Some("bravo"));

    // Second page: use page_token from first response
    let second_page = namespace
        .list_tables(ListTablesRequest {
            id: Some(vec![]),
            limit: Some(2),
            page_token: first_page.page_token.clone(),
            ..Default::default()
        })
        .await
        .unwrap();

    assert_eq!(second_page.tables, vec!["charlie"]);
    assert!(second_page.page_token.is_none());
}

#[tokio::test]
async fn test_list_tables_pagination_limit_zero() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);

    let mut req = CreateTableRequest::new();
    req.id = Some(vec!["alpha".to_string()]);
    namespace
        .create_table(req, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    let response = namespace
        .list_tables(ListTablesRequest {
            id: Some(vec![]),
            limit: Some(0),
            ..Default::default()
        })
        .await
        .unwrap();

    assert!(response.tables.is_empty());
    assert!(response.page_token.is_none());
}

#[tokio::test]
async fn test_list_tables_with_namespace_id() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    // First create a child namespace
    let mut create_ns_req = CreateNamespaceRequest::new();
    create_ns_req.id = Some(vec!["test_namespace".to_string()]);
    namespace.create_namespace(create_ns_req).await.unwrap();

    // Now list tables in the child namespace
    let mut request = ListTablesRequest::new();
    request.id = Some(vec!["test_namespace".to_string()]);

    let result = namespace.list_tables(request).await;
    // Should succeed (with manifest enabled) and return empty list (no tables yet)
    assert!(
        result.is_ok(),
        "list_tables should work with child namespace when manifest is enabled"
    );
    let response = result.unwrap();
    assert_eq!(
        response.tables.len(),
        0,
        "Namespace should have no tables yet"
    );
}

#[tokio::test]
async fn test_create_scalar_index() {
    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;

    let transaction_id = create_scalar_index(&namespace, "users", "users_id_idx").await;
    let dataset = open_dataset(&namespace, "users").await;
    let expected_transaction_id = dataset
        .read_transaction()
        .await
        .unwrap()
        .map(|transaction| transaction.uuid);
    assert_eq!(transaction_id, expected_transaction_id);
    let indices = dataset.load_indices().await.unwrap();
    assert!(indices.iter().any(|index| index.name == "users_id_idx"));
}

#[tokio::test]
async fn test_create_vector_index() {
    use lance_namespace::models::CreateTableIndexRequest;

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_vector_table(&namespace, "vectors").await;

    let mut create_index_request =
        CreateTableIndexRequest::new("vector".to_string(), "IVF_FLAT".to_string());
    create_index_request.id = Some(vec!["vectors".to_string()]);
    create_index_request.name = Some("vector_idx".to_string());
    create_index_request.distance_type = Some("l2".to_string());
    let transaction_id = namespace
        .create_table_index(create_index_request)
        .await
        .unwrap()
        .transaction_id;

    let dataset = open_dataset(&namespace, "vectors").await;
    let expected_transaction_id = dataset
        .read_transaction()
        .await
        .unwrap()
        .map(|transaction| transaction.uuid);
    assert_eq!(transaction_id, expected_transaction_id);
    let indices = dataset.load_indices().await.unwrap();
    assert!(indices.iter().any(|index| index.name == "vector_idx"));
}

const TEST_VECTOR_DIM: usize = 16;

fn clustered_vector(id: i32) -> Vec<f32> {
    let cluster = (id as usize) % 4;
    let within = (id as usize) / 4;
    let mut values = Vec::with_capacity(TEST_VECTOR_DIM);
    for d in 0..TEST_VECTOR_DIM {
        let center = if d / 4 == cluster { 50.0 } else { 0.0 };
        let coord = if d / 4 == cluster {
            (within as f32) * 0.25 + (((within + d) % 5) as f32) * 0.02
        } else {
            (within as f32) * 0.05 + (((within + d) % 3) as f32) * 0.01
        };
        values.push(center + coord);
    }
    values
}

fn create_clustered_vector_ipc_batch(start_id: i32, count: i32, null_ids: &[i32]) -> Vec<u8> {
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(item_field.clone(), TEST_VECTOR_DIM as i32),
            true,
        ),
    ]));
    let ids: Vec<i32> = (start_id..start_id + count).collect();
    let mut values = Vec::with_capacity(ids.len() * TEST_VECTOR_DIM);
    let mut valid = Vec::with_capacity(ids.len());
    for &id in &ids {
        values.extend(clustered_vector(id));
        valid.push(!null_ids.contains(&id));
    }
    let vectors = FixedSizeListArray::try_new(
        item_field,
        TEST_VECTOR_DIM as i32,
        Arc::new(Float32Array::from(values)),
        Some(NullBuffer::from(valid)),
    )
    .unwrap();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(ids)), Arc::new(vectors)],
    )
    .unwrap();
    create_ipc_data_from_batches(schema, vec![batch])
}

/// Creates a 2-fragment table with 320 rows, 4 null vectors, and 8 deleted rows
/// spanning both fragments, leaving 312 live rows (309 non-null vectors).
async fn create_multi_fragment_vector_table(
    namespace: &DirectoryNamespace,
    table_name: &str,
) -> Vec<Vec<f32>> {
    let table_id = vec![table_name.to_string()];
    let null_ids = [0, 80, 160, 240];

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(table_id.clone());
    namespace
        .create_table(
            create_req,
            Bytes::from(create_clustered_vector_ipc_batch(0, 160, &null_ids)),
        )
        .await
        .unwrap();

    namespace
        .insert_into_table(
            InsertIntoTableRequest {
                id: Some(table_id.clone()),
                mode: Some("append".to_string()),
                ..Default::default()
            },
            Bytes::from(create_clustered_vector_ipc_batch(160, 160, &null_ids)),
        )
        .await
        .unwrap();

    namespace
        .delete_from_table(DeleteFromTableRequest {
            id: Some(table_id),
            predicate: "id >= 156 AND id < 164".to_string(),
            ..Default::default()
        })
        .await
        .unwrap();

    let dataset = open_dataset(namespace, table_name).await;
    assert_eq!(dataset.get_fragments().len(), 2);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 312);

    [40, 81, 122, 203]
        .into_iter()
        .map(clustered_vector)
        .collect()
}

async fn assert_vector_index_recall(dataset: &Dataset, queries: &[Vec<f32>], nprobes: usize) {
    const K: usize = 10;
    let excluded_ids: HashSet<i32> = [0, 80, 160, 240].into_iter().chain(156..164).collect();
    let mut hits = 0usize;
    let total = queries.len() * K;

    for query in queries {
        let query_array = Float32Array::from(query.clone());
        let truth_batch = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .nearest("vector", &query_array, K)
            .unwrap()
            .use_index(false)
            .try_into_batch()
            .await
            .unwrap();
        let truth_ids: HashSet<i32> = truth_batch["id"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .collect();

        let indexed_batch = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .nearest("vector", &query_array, K)
            .unwrap()
            .nprobes(nprobes)
            .use_index(true)
            .try_into_batch()
            .await
            .unwrap();
        let indexed_ids: HashSet<i32> = indexed_batch["id"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .collect();

        assert!(
            indexed_ids.is_disjoint(&excluded_ids),
            "indexed search returned deleted or null rows: {indexed_ids:?}"
        );
        hits += truth_ids.intersection(&indexed_ids).count();
    }

    let recall = hits as f64 / total as f64;
    assert!(
        recall >= 0.5,
        "vector index recall@{K} was {recall:.3}, expected >= 0.5"
    );
}

#[derive(Default)]
struct VectorIndexBuildCase {
    index_type: &'static str,
    num_partitions: Option<i32>,
    target_partition_size: Option<i32>,
    sample_rate: Option<i32>,
    max_iterations: Option<i32>,
    num_sub_vectors: Option<i32>,
    num_bits: Option<i32>,
    m: Option<i32>,
    ef_construction: Option<i32>,
    expected_partitions: u64,
    expected_sub_vectors: Option<u64>,
    expected_pq_bits: Option<u64>,
    expected_rq_bits: Option<u64>,
    expected_m: Option<u64>,
    expected_ef_construction: Option<u64>,
}

#[rstest]
#[case::ivf_flat(VectorIndexBuildCase {
    index_type: "IVF_FLAT",
    num_partitions: Some(4),
    sample_rate: Some(32),
    max_iterations: Some(10),
    expected_partitions: 4,
    ..Default::default()
})]
#[case::ivf_flat_target_partition_size(VectorIndexBuildCase {
    index_type: "IVF_FLAT",
    target_partition_size: Some(70),
    sample_rate: Some(32),
    max_iterations: Some(10),
    expected_partitions: 4,
    ..Default::default()
})]
#[case::ivf_flat_num_partitions_precedence(VectorIndexBuildCase {
    index_type: "IVF_FLAT",
    num_partitions: Some(3),
    target_partition_size: Some(200),
    sample_rate: Some(32),
    max_iterations: Some(10),
    expected_partitions: 3,
    ..Default::default()
})]
#[case::ivf_pq_4bit(VectorIndexBuildCase {
    index_type: "IVF_PQ",
    num_partitions: Some(4),
    sample_rate: Some(32),
    max_iterations: Some(10),
    num_sub_vectors: Some(4),
    num_bits: Some(4),
    expected_partitions: 4,
    expected_sub_vectors: Some(4),
    expected_pq_bits: Some(4),
    ..Default::default()
})]
#[case::ivf_sq(VectorIndexBuildCase {
    index_type: "IVF_SQ",
    num_partitions: Some(4),
    sample_rate: Some(32),
    max_iterations: Some(10),
    expected_partitions: 4,
    ..Default::default()
})]
#[case::ivf_rq(VectorIndexBuildCase {
    index_type: "IVF_RQ",
    num_partitions: Some(4),
    sample_rate: Some(32),
    max_iterations: Some(10),
    num_bits: Some(4),
    expected_partitions: 4,
    expected_rq_bits: Some(4),
    ..Default::default()
})]
#[case::ivf_hnsw_flat(VectorIndexBuildCase {
    index_type: "IVF_HNSW_FLAT",
    num_partitions: Some(4),
    sample_rate: Some(32),
    max_iterations: Some(10),
    m: Some(8),
    ef_construction: Some(50),
    expected_partitions: 4,
    expected_m: Some(8),
    expected_ef_construction: Some(50),
    ..Default::default()
})]
#[case::ivf_hnsw_pq(VectorIndexBuildCase {
    index_type: "IVF_HNSW_PQ",
    num_partitions: Some(4),
    sample_rate: Some(32),
    max_iterations: Some(10),
    num_sub_vectors: Some(4),
    num_bits: Some(4),
    m: Some(8),
    ef_construction: Some(50),
    expected_partitions: 4,
    expected_sub_vectors: Some(4),
    expected_pq_bits: Some(4),
    expected_m: Some(8),
    expected_ef_construction: Some(50),
    ..Default::default()
})]
#[tokio::test]
async fn test_create_vector_index_applies_build_params(#[case] case: VectorIndexBuildCase) {
    let (namespace, _temp_dir) = create_test_namespace().await;
    let queries = create_multi_fragment_vector_table(&namespace, "vectors").await;

    let mut request =
        CreateTableIndexRequest::new("vector".to_string(), case.index_type.to_string());
    request.id = Some(vec!["vectors".to_string()]);
    request.name = Some("vector_idx".to_string());
    request.distance_type = Some("l2".to_string());
    request.num_partitions = case.num_partitions;
    request.target_partition_size = case.target_partition_size;
    request.sample_rate = case.sample_rate;
    request.max_iterations = case.max_iterations;
    request.num_sub_vectors = case.num_sub_vectors;
    request.num_bits = case.num_bits;
    request.m = case.m;
    request.ef_construction = case.ef_construction;

    namespace.create_table_index(request).await.unwrap();

    let dataset = open_dataset(&namespace, "vectors").await;
    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("vector_idx").await.unwrap()).unwrap();
    let seg = &stats["indices"][0];

    assert_eq!(
        seg["num_partitions"].as_u64(),
        Some(case.expected_partitions),
        "unexpected num_partitions for {}: {seg}",
        case.index_type
    );
    if let Some(expected_sub_vectors) = case.expected_sub_vectors {
        assert_eq!(
            seg["sub_index"]["num_sub_vectors"].as_u64(),
            Some(expected_sub_vectors),
            "unexpected num_sub_vectors for {}: {seg}",
            case.index_type
        );
    }
    if let Some(expected_pq_bits) = case.expected_pq_bits {
        assert_eq!(
            seg["sub_index"]["nbits"].as_u64(),
            Some(expected_pq_bits),
            "unexpected PQ nbits for {}: {seg}",
            case.index_type
        );
    }
    if let Some(expected_rq_bits) = case.expected_rq_bits {
        assert_eq!(
            seg["sub_index"]["num_bits"].as_u64(),
            Some(expected_rq_bits),
            "unexpected RQ num_bits for {}: {seg}",
            case.index_type
        );
    }
    if let Some(expected_m) = case.expected_m {
        assert_eq!(
            seg["sub_index"]["params"]["m"].as_u64(),
            Some(expected_m),
            "unexpected HNSW m for {}: {seg}",
            case.index_type
        );
    }
    if let Some(expected_ef_construction) = case.expected_ef_construction {
        assert_eq!(
            seg["sub_index"]["params"]["ef_construction"].as_u64(),
            Some(expected_ef_construction),
            "unexpected HNSW ef_construction for {}: {seg}",
            case.index_type
        );
    }

    assert_vector_index_recall(&dataset, &queries, case.expected_partitions as usize).await;
}

#[rstest]
#[case::zero_partitions("IVF_FLAT", Some(0), None, None, None, "num_partitions")]
#[case::invalid_pq_bits("IVF_PQ", None, None, Some(6), None, "num_bits")]
#[case::uneven_sub_vectors("IVF_PQ", None, Some(3), None, None, "must divide")]
#[case::uneven_hnsw_sub_vectors("IVF_HNSW_PQ", None, Some(3), None, None, "must divide")]
#[case::small_hnsw_m("IVF_HNSW_FLAT", None, None, None, Some(2), "m must be at least 4")]
#[tokio::test]
async fn test_create_vector_index_rejects_invalid_params(
    #[case] index_type: &str,
    #[case] num_partitions: Option<i32>,
    #[case] num_sub_vectors: Option<i32>,
    #[case] num_bits: Option<i32>,
    #[case] m: Option<i32>,
    #[case] expected_fragment: &str,
    // Index creation also finds a column whose name differs only in case.
    #[values("vector", "VECTOR")] column: &str,
) {
    let (namespace, _temp_dir) = create_test_namespace().await;
    create_vector_table(&namespace, "vectors").await;

    let mut request = CreateTableIndexRequest::new(column.to_string(), index_type.to_string());
    request.id = Some(vec!["vectors".to_string()]);
    request.num_partitions = num_partitions;
    request.num_sub_vectors = num_sub_vectors;
    request.num_bits = num_bits;
    request.m = m;

    let error = namespace
        .create_table_index(request)
        .await
        .expect_err("invalid vector index param should fail");
    let message = error.to_string();
    assert_eq!(mutation_error_code(error), ErrorCode::InvalidInput);
    assert!(
        message.contains(expected_fragment),
        "expected '{expected_fragment}' in error message: {message}"
    );
}

#[tokio::test]
async fn test_list_table_indices() {
    use lance_namespace::models::{CreateTableIndexRequest, ListTableIndicesRequest};

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;
    create_scalar_index(&namespace, "users", "a_idx").await;
    create_scalar_index(&namespace, "users", "b_idx").await;
    let transaction_id = create_scalar_index(&namespace, "users", "users_id_idx").await;

    let response = namespace
        .list_table_indices(ListTableIndicesRequest {
            id: Some(vec!["users".to_string()]),
            ..Default::default()
        })
        .await
        .unwrap();

    assert_eq!(response.indexes.len(), 3);
    assert_eq!(response.indexes[0].index_name, "a_idx");
    assert_eq!(response.indexes[1].index_name, "b_idx");
    assert_eq!(response.indexes[2].index_name, "users_id_idx");
    assert!(response.page_token.is_none());
    let users_id_idx = response
        .indexes
        .iter()
        .find(|index| index.index_name == "users_id_idx")
        .unwrap();
    assert_eq!(users_id_idx.columns, vec!["id"]);
    assert_eq!(users_id_idx.status, "SUCCEEDED");

    // Enriched fields populated from the index metadata for a scalar index.
    assert_eq!(users_id_idx.index_type.as_deref(), Some("BTree"));
    assert!(
        users_id_idx
            .type_url
            .as_deref()
            .is_some_and(|s| !s.is_empty())
    );
    assert_eq!(users_id_idx.num_indexed_rows, Some(3));
    assert_eq!(users_id_idx.num_unindexed_rows, Some(0));
    assert_eq!(users_id_idx.num_segments, Some(1));
    assert!(users_id_idx.size_bytes.is_some_and(|size| size > 0));
    assert!(users_id_idx.created_at.is_some());
    assert!(users_id_idx.index_version.is_some());
    assert!(users_id_idx.index_details.is_some());

    let dataset = open_dataset(&namespace, "users").await;
    let expected_transaction_id = dataset
        .read_transaction()
        .await
        .unwrap()
        .map(|transaction| transaction.uuid);
    assert_eq!(transaction_id, expected_transaction_id);
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(
        indices
            .iter()
            .filter(|index| index.name == "users_id_idx")
            .count(),
        1
    );

    let first_page = namespace
        .list_table_indices(ListTableIndicesRequest {
            id: Some(vec!["users".to_string()]),
            limit: Some(2),
            ..Default::default()
        })
        .await
        .unwrap();

    assert_eq!(first_page.indexes.len(), 2);
    assert_eq!(first_page.indexes[0].index_name, "a_idx");
    assert_eq!(first_page.indexes[1].index_name, "b_idx");
    assert_eq!(first_page.page_token.as_deref(), Some("b_idx"));

    let second_page = namespace
        .list_table_indices(ListTableIndicesRequest {
            id: Some(vec!["users".to_string()]),
            page_token: first_page.page_token.clone(),
            limit: Some(2),
            ..Default::default()
        })
        .await
        .unwrap();

    assert_eq!(second_page.indexes.len(), 1);
    assert_eq!(second_page.indexes[0].index_name, "users_id_idx");
    assert!(second_page.page_token.is_none());

    // A vector index exercises a different type_url, index_type, and details payload.
    create_vector_table(&namespace, "vectors").await;
    let mut create_index_request =
        CreateTableIndexRequest::new("vector".to_string(), "IVF_FLAT".to_string());
    create_index_request.id = Some(vec!["vectors".to_string()]);
    create_index_request.name = Some("vector_idx".to_string());
    create_index_request.distance_type = Some("l2".to_string());
    namespace
        .create_table_index(create_index_request)
        .await
        .unwrap();

    let vector_response = namespace
        .list_table_indices(ListTableIndicesRequest {
            id: Some(vec!["vectors".to_string()]),
            ..Default::default()
        })
        .await
        .unwrap();

    assert_eq!(vector_response.indexes.len(), 1);
    let vector_idx = &vector_response.indexes[0];
    assert_eq!(vector_idx.index_name, "vector_idx");
    assert_eq!(vector_idx.columns, vec!["vector"]);
    assert_eq!(vector_idx.index_type.as_deref(), Some("IVF_FLAT"));
    assert!(
        vector_idx
            .type_url
            .as_deref()
            .is_some_and(|s| !s.is_empty())
    );
    assert!(vector_idx.num_indexed_rows.is_some());
    assert!(vector_idx.num_unindexed_rows.is_some());
    assert_eq!(vector_idx.num_segments, Some(1));
    assert!(vector_idx.created_at.is_some());
    assert!(vector_idx.index_version.is_some());
    assert!(vector_idx.index_details.is_some());
}

#[tokio::test]
async fn test_describe_table_index_stats() {
    use lance_namespace::models::DescribeTableIndexStatsRequest;

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;
    let transaction_id = create_scalar_index(&namespace, "users", "users_id_idx").await;

    let response = namespace
        .describe_table_index_stats(DescribeTableIndexStatsRequest {
            id: Some(vec!["users".to_string()]),
            index_name: Some("users_id_idx".to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(response.index_type, Some("BTree".to_string()));
    assert_eq!(response.num_indices, Some(1));
    assert_eq!(response.num_indexed_rows, Some(3));
    assert_eq!(response.num_unindexed_rows, Some(0));

    let dataset = open_dataset(&namespace, "users").await;
    let expected_transaction_id = dataset
        .read_transaction()
        .await
        .unwrap()
        .map(|transaction| transaction.uuid);
    assert_eq!(transaction_id, expected_transaction_id);
    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("users_id_idx").await.unwrap()).unwrap();
    assert_eq!(stats["index_type"], "BTree");
    assert_eq!(stats["num_indices"], 1);
    assert_eq!(stats["num_indexed_rows"], 3);
    assert_eq!(stats["num_unindexed_rows"], 0);
}

#[tokio::test]
async fn test_describe_transaction() {
    use lance_namespace::models::DescribeTransactionRequest;

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;
    let transaction_id = create_scalar_index(&namespace, "users", "users_id_idx").await;
    let dataset = open_dataset(&namespace, "users").await;
    let latest_transaction = dataset.read_transaction().await.unwrap();
    assert_eq!(
        transaction_id,
        latest_transaction
            .as_ref()
            .map(|transaction| transaction.uuid.clone())
    );

    if let Some(transaction_id) = transaction_id {
        let response = namespace
            .describe_transaction(DescribeTransactionRequest {
                id: Some(vec!["users".to_string(), transaction_id.clone()]),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(response.status, "SUCCEEDED");
        assert_eq!(
            response
                .properties
                .as_ref()
                .and_then(|props| props.get("operation")),
            Some(&"CreateIndex".to_string())
        );
        assert_eq!(
            response
                .properties
                .as_ref()
                .and_then(|props| props.get("uuid")),
            Some(&transaction_id)
        );
    } else {
        assert!(latest_transaction.is_none());
    }
}

#[tokio::test]
async fn test_drop_table_index() {
    use lance_namespace::models::{DropTableIndexRequest, ListTableIndicesRequest};

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;
    let create_transaction_id = create_scalar_index(&namespace, "users", "users_id_idx").await;

    let drop_transaction_id = namespace
        .drop_table_index(DropTableIndexRequest {
            id: Some(vec!["users".to_string()]),
            index_name: Some("users_id_idx".to_string()),
            ..Default::default()
        })
        .await
        .unwrap()
        .transaction_id;

    let dataset = open_dataset(&namespace, "users").await;
    let previous_dataset = dataset
        .checkout_version(dataset.version().version - 1)
        .await
        .unwrap();
    let previous_transaction_id = previous_dataset
        .read_transaction()
        .await
        .unwrap()
        .map(|transaction| transaction.uuid);
    assert_eq!(create_transaction_id, previous_transaction_id);
    let expected_drop_transaction_id = dataset
        .read_transaction()
        .await
        .unwrap()
        .map(|transaction| transaction.uuid);
    assert_eq!(drop_transaction_id, expected_drop_transaction_id);
    let indices = dataset.load_indices().await.unwrap();
    assert!(!indices.iter().any(|index| index.name == "users_id_idx"));

    let list_response = namespace
        .list_table_indices(ListTableIndicesRequest {
            id: Some(vec!["users".to_string()]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(list_response.indexes.is_empty());
}

#[tokio::test]
async fn test_describe_table() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    // Create a table first
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);

    let mut create_request = CreateTableRequest::new();
    create_request.id = Some(vec!["test_table".to_string()]);
    namespace
        .create_table(create_request, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Describe the table
    let mut request = DescribeTableRequest::new();
    request.id = Some(vec!["test_table".to_string()]);
    let response = namespace.describe_table(request).await.unwrap();

    assert!(response.location.is_some());
    assert!(response.location.unwrap().ends_with("test_table.lance"));
}

#[tokio::test]
async fn test_describe_nonexistent_table() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    let mut request = DescribeTableRequest::new();
    request.id = Some(vec!["nonexistent".to_string()]);

    let result = namespace.describe_table(request).await;
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("Table not found"));
}

#[tokio::test]
async fn test_table_exists() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    // Create a table
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);

    let mut create_request = CreateTableRequest::new();
    create_request.id = Some(vec!["existing_table".to_string()]);
    namespace
        .create_table(create_request, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Check existing table
    let mut request = TableExistsRequest::new();
    request.id = Some(vec!["existing_table".to_string()]);
    let result = namespace.table_exists(request).await;
    assert!(result.is_ok());

    // Check non-existent table
    let mut request = TableExistsRequest::new();
    request.id = Some(vec!["nonexistent".to_string()]);
    let result = namespace.table_exists(request).await;
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("Table not found"));
}

#[rstest]
#[case::directory_only(false, vec!["t"])]
#[case::manifest_root(true, vec!["t"])]
#[case::manifest_child(true, vec!["n", "t"])]
#[tokio::test]
async fn test_table_exists_checks_requested_version(
    #[case] manifest_enabled: bool,
    #[case] id: Vec<&str>,
) {
    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .manifest_enabled(manifest_enabled)
        .build()
        .await
        .unwrap();
    let id: Vec<String> = id.into_iter().map(String::from).collect();
    if id.len() > 1 {
        let mut request = CreateNamespaceRequest::new();
        request.id = Some(id[..id.len() - 1].to_vec());
        namespace.create_namespace(request).await.unwrap();
    }
    let mut request = CreateTableRequest::new();
    request.id = Some(id.clone());
    namespace
        .create_table(request, Bytes::from(create_scalar_table_ipc_data()))
        .await
        .unwrap();

    let exists = |version: Option<i64>| {
        let mut request = TableExistsRequest::new();
        request.id = Some(id.clone());
        request.version = version;
        namespace.table_exists(request)
    };
    exists(None).await.unwrap();
    exists(Some(1)).await.unwrap();

    let err = exists(Some(2)).await.unwrap_err();
    assert_eq!(mutation_error_code(err), ErrorCode::TableVersionNotFound);
}

#[rstest]
#[case::directory_only(false)]
#[case::manifest(true)]
#[tokio::test]
async fn test_table_exists_finds_a_readable_version_under_an_unreadable_head(
    #[case] manifest_enabled: bool,
) {
    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .manifest_enabled(manifest_enabled)
        .build()
        .await
        .unwrap();
    let mut request = CreateTableRequest::new();
    request.id = Some(vec!["t".to_string()]);
    namespace
        .create_table(request, Bytes::from(create_scalar_table_ipc_data()))
        .await
        .unwrap();
    let dataset = open_dataset(&namespace, "t").await;
    let head = append_unreadable_manifest(&namespace, &dataset).await;

    let exists = |version: i64| {
        let mut request = TableExistsRequest::new();
        request.id = Some(vec!["t".to_string()]);
        request.version = Some(version);
        namespace.table_exists(request)
    };
    exists(1).await.unwrap();
    exists(head).await.unwrap_err();
}

#[tokio::test]
async fn test_drop_table() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    // Create a table
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);

    let mut create_request = CreateTableRequest::new();
    create_request.id = Some(vec!["table_to_drop".to_string()]);
    namespace
        .create_table(create_request, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Verify it exists
    let mut exists_request = TableExistsRequest::new();
    exists_request.id = Some(vec!["table_to_drop".to_string()]);
    assert!(namespace.table_exists(exists_request.clone()).await.is_ok());

    // Drop the table
    let mut drop_request = DropTableRequest::new();
    drop_request.id = Some(vec!["table_to_drop".to_string()]);
    let response = namespace.drop_table(drop_request).await.unwrap();
    assert!(response.location.is_some());

    // Verify it no longer exists
    assert!(namespace.table_exists(exists_request).await.is_err());
}

/// Write tables without a manifest, then reopen the root with both the manifest
/// and directory listing enabled.
async fn reopen_with_manifest(
    root: &str,
    migration_enabled: bool,
    table_names: &[&str],
) -> DirectoryNamespace {
    let directory_only = DirectoryNamespaceBuilder::new(root)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();
    for table_name in table_names {
        create_scalar_table(&directory_only, table_name).await;
    }
    DirectoryNamespaceBuilder::new(root)
        .dir_listing_to_manifest_migration_enabled(migration_enabled)
        .build()
        .await
        .unwrap()
}

#[rstest]
#[tokio::test]
async fn test_drop_table_missing_from_manifest(#[values(false, true)] migration_enabled: bool) {
    let temp_dir = TempStdDir::default();
    let namespace = reopen_with_manifest(
        temp_dir.to_str().unwrap(),
        migration_enabled,
        &["users", "orders"],
    )
    .await;

    let mut request = DropTableRequest::new();
    request.id = Some(vec!["users".to_string()]);
    let response = namespace.drop_table(request.clone()).await.unwrap();
    assert!(response.location.unwrap().ends_with("users.lance"));
    assert!(!temp_dir.join("users.lance").exists());

    let mut list_request = ListTablesRequest::new();
    list_request.id = Some(vec![]);
    let tables = namespace.list_tables(list_request).await.unwrap().tables;
    assert_eq!(tables, ["orders"]);
    let orders = open_dataset(&namespace, "orders").await;
    assert_eq!(orders.count_rows(None).await.unwrap(), 3);

    let error = namespace.drop_table(request).await.unwrap_err();
    assert_eq!(mutation_error_code(error), ErrorCode::TableNotFound);
}

/// Dropping a table by its directory must not delete what a table registered
/// under another ID reads, also when the root table's name contains a `$`, the
/// separator of the child ID the directory is registered under.
#[rstest]
#[case::ordinary("users")]
#[case::dollar("team$people")]
#[tokio::test]
async fn test_drop_table_missing_from_manifest_keeps_registered_directory(
    #[case] table_name: &str,
    #[values(false, true)] migration_enabled: bool,
) {
    use lance_namespace::models::RegisterTableRequest;

    let temp_dir = TempStdDir::default();
    let namespace =
        reopen_with_manifest(temp_dir.to_str().unwrap(), migration_enabled, &[table_name]).await;
    let mut request = CreateNamespaceRequest::new();
    request.id = Some(vec!["team".to_string()]);
    namespace.create_namespace(request).await.unwrap();
    let mut request = RegisterTableRequest::new(format!("{table_name}.lance"));
    request.id = Some(vec!["team".to_string(), "people".to_string()]);
    namespace.register_table(request).await.unwrap();

    let mut request = DropTableRequest::new();
    request.id = Some(vec![table_name.to_string()]);
    let result = namespace.drop_table(request).await;
    assert!(
        temp_dir.join(format!("{table_name}.lance")).exists(),
        "registered table data was deleted; drop result: {result:?}"
    );
    assert_eq!(
        mutation_error_code(result.unwrap_err()),
        ErrorCode::InvalidInput
    );
    let mut request = DescribeTableRequest::new();
    request.id = Some(vec!["team".to_string(), "people".to_string()]);
    let location = namespace.describe_table(request).await.unwrap().location;
    let people = Dataset::open(&location.unwrap()).await.unwrap();
    assert_eq!(people.count_rows(None).await.unwrap(), 3);
}

// The working directory is process-wide. Even a lock shared by the tests that
// change it would leave other tests free to resolve paths against the wrong root.
#[must_use]
fn rerun_in_child_process() -> bool {
    const CHILD: &str = "LANCE_NAMESPACE_CHDIR_TEST";
    let thread = std::thread::current();
    let name = thread.name().expect("libtest names test threads");
    if std::env::var_os(CHILD).is_some_and(|value| value == name) {
        return false;
    }

    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture"])
        .env(CHILD, name)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    // libtest also exits successfully when the filter matches no tests.
    assert!(
        output.status.success() && stdout.contains("test result: ok. 1 passed;"),
        "child run of {name} exited with {}\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    true
}

struct RestoreDir(std::path::PathBuf);

impl Drop for RestoreDir {
    fn drop(&mut self) {
        std::env::set_current_dir(&self.0).unwrap();
    }
}

/// With a relative root, a change of directory before the first write must not
/// make the drop check a catalog under the new directory: the directory it
/// deletes stays under the build-time root, where a table registered under
/// another ID still uses it.
#[tokio::test]
async fn test_drop_table_missing_from_manifest_checks_build_time_catalog() {
    use lance_namespace::models::RegisterTableRequest;

    if rerun_in_child_process() {
        return;
    }

    let temp_dir = TempStdDir::default();
    let first = temp_dir.join("a");
    let second = temp_dir.join("b");
    std::fs::create_dir_all(&first).unwrap();
    std::fs::create_dir_all(&second).unwrap();
    let root = first.join("db");
    let setup = reopen_with_manifest(root.to_str().unwrap(), false, &["users"]).await;
    let mut request = CreateNamespaceRequest::new();
    request.id = Some(vec!["team".to_string()]);
    setup.create_namespace(request).await.unwrap();
    let mut request = RegisterTableRequest::new("users.lance".to_string());
    request.id = Some(vec!["team".to_string(), "people".to_string()]);
    setup.register_table(request).await.unwrap();

    // Restored before `temp_dir` is removed, since it is dropped first.
    let _restore = RestoreDir(std::env::current_dir().unwrap());
    std::env::set_current_dir(&first).unwrap();
    let namespace = DirectoryNamespaceBuilder::new("db")
        .session(Arc::new(Session::default()))
        .build()
        .await
        .unwrap();
    std::env::set_current_dir(&second).unwrap();

    let mut request = DropTableRequest::new();
    request.id = Some(vec!["users".to_string()]);
    let result = namespace.drop_table(request).await;
    let data = root.join("users.lance");
    assert!(
        data.exists(),
        "registered table data was deleted after chdir; drop result: {result:?}"
    );
    assert_eq!(
        mutation_error_code(result.unwrap_err()),
        ErrorCode::InvalidInput
    );
    let users = Dataset::open(data.to_str().unwrap()).await.unwrap();
    assert_eq!(users.count_rows(None).await.unwrap(), 3);
}

/// The namespace must find a table under the directory the writer created,
/// whether the store keeps the name as written (local) or percent-encodes it
/// (in-memory).
#[rstest]
#[case::non_ascii("caf\u{e9}")]
#[case::bracket("t[1]")]
#[case::tilde("a~b")]
#[tokio::test]
async fn test_table_name_with_path_escaped_characters(
    #[case] table_name: &str,
    #[values(false, true)] manifest_enabled: bool,
    #[values(false, true)] in_memory: bool,
) {
    let temp_dir = TempStdDir::default();
    let root = if in_memory {
        "memory:///catalog"
    } else {
        temp_dir.to_str().unwrap()
    };
    let namespace = DirectoryNamespaceBuilder::new(root)
        .session(Arc::new(Session::default()))
        .manifest_enabled(manifest_enabled)
        .build()
        .await
        .unwrap();
    let id = Some(vec![table_name.to_string()]);

    let mut create_request = CreateTableRequest::new();
    create_request.id = id.clone();
    namespace
        .create_table(
            create_request,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();
    if !in_memory {
        assert!(temp_dir.join(format!("{table_name}.lance")).is_dir());
    }

    let mut describe_request = DescribeTableRequest::new();
    describe_request.id = id.clone();
    let location = namespace
        .describe_table(describe_request)
        .await
        .unwrap()
        .location
        .unwrap();
    let dataset = namespace
        .configured_builder(&location)
        .load()
        .await
        .unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);

    let mut exists_request = TableExistsRequest::new();
    exists_request.id = id.clone();
    namespace
        .table_exists(exists_request.clone())
        .await
        .unwrap();

    // A listing reports the directory name as the store keeps it, which is the
    // raw name on a local store and percent-encoded in memory.
    let table_dir = namespace.table_path(table_name);
    let listed_name = table_dir
        .filename()
        .unwrap()
        .strip_suffix(".lance")
        .unwrap()
        .to_string();
    assert_eq!(listed_name == table_name, !in_memory);
    let mut list_request = ListTablesRequest::new();
    list_request.id = Some(vec![]);
    let tables = namespace.list_tables(list_request).await.unwrap().tables;
    assert_eq!(tables, vec![listed_name]);

    let mut drop_request = DropTableRequest::new();
    drop_request.id = id;
    namespace.drop_table(drop_request).await.unwrap();
    assert!(namespace.table_exists(exists_request).await.is_err());
    if !in_memory {
        assert!(!temp_dir.join(format!("{table_name}.lance")).exists());
    }
}

/// Releases before the provider-derived table path wrote the markers of `t[1]`
/// to `t%5B1%5D.lance`. A table declared there before an upgrade must stay
/// declared: it exists, cannot be declared again, and is gone after a drop,
/// which leaves other files under the legacy name alone. With only the marker
/// there, as 15.0.0 leaves it, the drop leaves an empty directory that must not
/// be listed as a table.
#[rstest]
#[case::marker_only(false)]
#[case::with_other_files(true)]
#[tokio::test]
async fn test_table_declared_by_an_earlier_release_stays_declared(#[case] other_files: bool) {
    let temp_dir = TempStdDir::default();
    let legacy_dir = temp_dir.join("t%5B1%5D.lance");
    std::fs::create_dir_all(&legacy_dir).unwrap();
    std::fs::write(legacy_dir.join(".lance-reserved"), b"").unwrap();
    if other_files {
        std::fs::write(legacy_dir.join("sentinel"), b"keep").unwrap();
    }

    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .session(Arc::new(Session::default()))
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();
    let id = Some(vec!["t[1]".to_string()]);

    let mut exists_request = TableExistsRequest::new();
    exists_request.id = id.clone();
    namespace
        .table_exists(exists_request.clone())
        .await
        .unwrap();

    let mut declare_request = DeclareTableRequest::new();
    declare_request.id = id.clone();
    let msg = namespace
        .declare_table(declare_request)
        .await
        .expect_err("a table declared by an earlier release must not be declared again")
        .to_string();
    assert!(msg.contains("already exists"), "{msg}");
    assert!(!temp_dir.join("t[1].lance").exists());

    let mut drop_request = DropTableRequest::new();
    drop_request.id = id;
    namespace.drop_table(drop_request).await.unwrap();
    assert!(namespace.table_exists(exists_request).await.is_err());
    assert!(!legacy_dir.join(".lance-reserved").exists());

    let mut list_request = ListTablesRequest::new();
    list_request.id = Some(vec![]);
    let tables = namespace.list_tables(list_request).await.unwrap().tables;
    if other_files {
        assert_eq!(std::fs::read(legacy_dir.join("sentinel")).unwrap(), b"keep");
        assert_eq!(tables, vec!["t%5B1%5D".to_string()]);
    } else {
        assert!(tables.is_empty(), "{tables:?}");
    }
}

/// A relative root resolves against the current directory each time it is
/// read. Pointing `root` at another relative path after the build stands in
/// for a change of directory: a table's path, which drop deletes, must stay
/// under the base path captured when the namespace was built.
#[rstest]
#[case::local(false, "t[1].lance")]
#[case::in_memory(true, "t%5B1%5D.lance")]
#[tokio::test]
async fn test_table_path_stays_under_build_time_base_path(
    #[case] in_memory: bool,
    #[case] expected_dir: &str,
) {
    let temp_dir = TempStdDir::default();
    let root = if in_memory {
        "memory:///catalog"
    } else {
        temp_dir.to_str().unwrap()
    };
    let mut namespace = DirectoryNamespaceBuilder::new(root)
        .session(Arc::new(Session::default()))
        .build()
        .await
        .unwrap();
    let base_path = namespace.base_path.clone();
    namespace.root = if in_memory {
        "memory:///elsewhere".to_string()
    } else {
        "elsewhere/catalog".to_string()
    };

    assert_eq!(
        namespace.table_path("t[1]"),
        Path::parse(format!("{base_path}/{expected_dir}")).unwrap()
    );
}

/// Moves the working directory the first time a path is extracted, the way
/// another thread's `chdir` could land between two resolutions of a relative
/// root.
#[derive(Debug)]
struct ChdirOnFirstExtractProvider {
    next_dir: std::path::PathBuf,
    armed: std::sync::atomic::AtomicBool,
}

#[async_trait]
impl StorageProvider for ChdirOnFirstExtractProvider {
    async fn new_backend(&self, url: Url, params: &StorageParams) -> Result<BackendConfig> {
        StorageProvider::new_backend(&FileStoreProvider, url, params).await
    }

    fn extract_path(&self, url: &Url) -> Result<Path> {
        let path = StorageProvider::extract_path(&FileStoreProvider, url)?;
        if self.armed.swap(false, Ordering::SeqCst) {
            std::env::set_current_dir(&self.next_dir).unwrap();
        }
        Ok(path)
    }
}

/// A change of directory while a table path is derived must not mix two roots:
/// with a relative root `db` built in `a`, resolving the table under `a/db/nested`
/// would still match the root prefix and drop `a/db/nested/db/t.lance`.
#[tokio::test]
async fn test_drop_table_with_relative_root_ignores_concurrent_chdir() {
    if rerun_in_child_process() {
        return;
    }

    let temp_dir = TempStdDir::default();
    let first = temp_dir.join("a");
    let second = first.join("db").join("nested");
    for dir in [&first, &second] {
        let sentinel = dir.join("db").join("t.lance").join("sentinel");
        std::fs::create_dir_all(sentinel.parent().unwrap()).unwrap();
        std::fs::write(sentinel, b"keep").unwrap();
    }

    // Restored before `temp_dir` is removed, since it is dropped first.
    let _restore = RestoreDir(std::env::current_dir().unwrap());
    std::env::set_current_dir(&first).unwrap();
    let session = Arc::new(Session::default());
    let namespace = DirectoryNamespaceBuilder::new("db")
        .session(session.clone())
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();
    session.store_registry().insert(
        "file",
        Arc::new(ChdirOnFirstExtractProvider {
            next_dir: second.clone(),
            armed: std::sync::atomic::AtomicBool::new(true),
        }),
    );

    let mut request = DropTableRequest::new();
    request.id = Some(vec!["t".to_string()]);
    namespace.drop_table(request).await.unwrap();

    assert!(!first.join("db").join("t.lance").exists());
    assert!(second.join("db").join("t.lance").join("sentinel").exists());
}

/// A change of directory before the first write must not move the namespace.
/// With a relative root, the catalog, the drops and every table the namespace
/// opens must stay under the build-time directory, also when the new directory
/// holds a table of the same name.
#[tokio::test]
async fn test_relative_root_stays_put_after_chdir_before_first_write() {
    if rerun_in_child_process() {
        return;
    }

    let id = Some(vec!["t".to_string()]);
    let create_request = || CreateTableRequest {
        id: id.clone(),
        ..Default::default()
    };
    let ipc_data = bytes::Bytes::from(create_non_empty_test_ipc_data());

    let temp_dir = TempStdDir::default();
    let second = temp_dir.join("b");
    let other_root = second.join("db");
    std::fs::create_dir_all(&other_root).unwrap();
    DirectoryNamespaceBuilder::new(other_root.to_str().unwrap())
        .manifest_enabled(false)
        .build()
        .await
        .unwrap()
        .create_table(create_request(), ipc_data.clone())
        .await
        .unwrap();

    // Restored before `temp_dir` is removed, since it is dropped first.
    let _restore = RestoreDir(std::env::current_dir().unwrap());
    for manifest_enabled in [true, false] {
        let first = temp_dir.join(format!("a_{manifest_enabled}"));
        std::fs::create_dir_all(&first).unwrap();
        std::env::set_current_dir(&first).unwrap();
        let namespace = DirectoryNamespaceBuilder::new("db")
            .session(Arc::new(Session::default()))
            .manifest_enabled(manifest_enabled)
            .build()
            .await
            .unwrap();
        std::env::set_current_dir(&second).unwrap();

        let created = namespace
            .create_table(create_request(), ipc_data.clone())
            .await
            .unwrap();
        assert_eq!(
            first.join("db").join("__manifest").exists(),
            manifest_enabled
        );
        assert!(first.join("db").join("t.lance").exists());

        namespace
            .delete_from_table(DeleteFromTableRequest {
                id: id.clone(),
                predicate: "id = 1".to_string(),
                ..Default::default()
            })
            .await
            .unwrap();
        namespace
            .alter_table_drop_columns(AlterTableDropColumnsRequest {
                id: id.clone(),
                columns: vec!["name".to_string()],
                ..Default::default()
            })
            .await
            .unwrap();
        let table = Dataset::open(first.join("db").join("t.lance").to_str().unwrap())
            .await
            .unwrap();
        assert_eq!(table.count_rows(None).await.unwrap(), 1);
        assert_eq!(table.schema().fields.len(), 1);

        // The returned locations open the table the namespace created, not the
        // table of the same name under the current directory.
        let described = namespace
            .describe_table(DescribeTableRequest {
                id: id.clone(),
                load_detailed_metadata: Some(true),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(described.version, Some(table.version().version as i64));
        for location in [&created.location, &described.location] {
            let reopened = Dataset::open(location.as_deref().unwrap()).await.unwrap();
            assert_eq!(reopened.schema().fields.len(), 1);
            assert_eq!(reopened.version().version, table.version().version);
            assert_eq!(reopened.count_rows(None).await.unwrap(), 1);
        }

        namespace
            .drop_table(DropTableRequest {
                id: id.clone(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(!first.join("db").join("t.lance").exists());

        // The table of the same name under the new directory is untouched.
        assert!(!other_root.join("__manifest").exists());
        let other = Dataset::open(other_root.join("t.lance").to_str().unwrap())
            .await
            .unwrap();
        assert_eq!(other.version().version, 1);
        assert_eq!(other.count_rows(None).await.unwrap(), 2);
        assert_eq!(other.schema().fields.len(), 2);
    }
}

/// A `~` root names the home directory, as it does for the store, so the
/// catalog is opened there and not under a literal `~` in the current directory,
/// and the returned locations name the home directory too.
#[tokio::test]
async fn test_tilde_root_opens_the_catalog_under_the_home_directory() {
    let Some(home) = std::env::home_dir() else {
        return;
    };
    let namespace = DirectoryNamespaceBuilder::new("~/lance-ns-tilde-test")
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();

    let expected = Url::from_directory_path(home.join("lance-ns-tilde-test")).unwrap();
    assert_eq!(
        namespace.resolved_root,
        expected.as_str().trim_end_matches('/')
    );
    assert_eq!(
        std::path::PathBuf::from(&namespace.root),
        home.join("lance-ns-tilde-test")
    );
}

#[tokio::test]
async fn test_drop_nonexistent_table() {
    let (namespace, _temp_dir) = create_test_namespace().await;

    let mut request = DropTableRequest::new();
    request.id = Some(vec!["nonexistent".to_string()]);

    // Should not fail when dropping non-existent table (idempotent)
    let result = namespace.drop_table(request).await;
    // The operation might succeed or fail depending on implementation
    // But it should not panic
    let _ = result;
}

#[tokio::test]
async fn test_list_all_tables() {
    use lance_namespace::models::ListTablesRequest;

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "alpha").await;
    create_scalar_table(&namespace, "beta").await;

    let request = ListTablesRequest {
        id: Some(vec![]),
        page_token: None,
        limit: None,
        ..Default::default()
    };
    let response = namespace.list_all_tables(request).await.unwrap();
    let mut tables = response.tables;
    tables.sort();
    assert_eq!(tables, vec!["alpha", "beta"]);
}

#[rstest]
#[case::directory_first(true, false)]
#[case::manifest_first(true, true)]
#[case::manifest_only(false, false)]
#[tokio::test]
async fn test_list_all_tables_includes_child_namespaces(
    #[case] dir_listing_enabled: bool,
    #[case] migration_enabled: bool,
) {
    use lance_namespace::models::{DeclareTableRequest, ListTablesRequest};

    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .dir_listing_enabled(dir_listing_enabled)
        .dir_listing_to_manifest_migration_enabled(migration_enabled)
        .build()
        .await
        .unwrap();

    for id in [vec!["n"], vec!["n", "c"]] {
        let mut request = CreateNamespaceRequest::new();
        request.id = Some(id.into_iter().map(String::from).collect());
        namespace.create_namespace(request).await.unwrap();
    }
    for id in [vec!["alpha"], vec!["n", "t1"], vec!["n", "c", "t2"]] {
        let mut request = CreateTableRequest::new();
        request.id = Some(id.into_iter().map(String::from).collect());
        namespace
            .create_table(request, Bytes::from(create_scalar_table_ipc_data()))
            .await
            .unwrap();
    }
    let mut declare = DeclareTableRequest::new();
    declare.id = Some(vec!["n".to_string(), "declared".to_string()]);
    namespace.declare_table(declare).await.unwrap();

    let list_all = |include_declared: Option<bool>| {
        let request = ListTablesRequest {
            include_declared,
            ..Default::default()
        };
        namespace.list_all_tables(request)
    };
    assert_eq!(
        list_all(None).await.unwrap().tables,
        vec!["alpha", "n$c$t2", "n$declared", "n$t1"]
    );
    assert_eq!(
        list_all(Some(false)).await.unwrap().tables,
        vec!["alpha", "n$c$t2", "n$t1"]
    );

    let request = ListTablesRequest {
        limit: Some(2),
        page_token: Some("alpha".to_string()),
        ..Default::default()
    };
    let response = namespace.list_all_tables(request).await.unwrap();
    assert_eq!(response.tables, vec!["n$c$t2", "n$declared"]);
    assert_eq!(response.page_token.as_deref(), Some("n$declared"));
}

#[rstest]
#[case::directory_first(true, false)]
#[case::manifest_first(true, true)]
#[case::manifest_only(false, false)]
#[tokio::test]
async fn test_list_all_tables_root_name_with_delimiter(
    #[case] dir_listing_enabled: bool,
    #[case] migration_enabled: bool,
) {
    use lance_namespace::models::ListTablesRequest;

    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .dir_listing_enabled(dir_listing_enabled)
        .dir_listing_to_manifest_migration_enabled(migration_enabled)
        .build()
        .await
        .unwrap();

    let mut request = CreateNamespaceRequest::new();
    request.id = Some(vec!["a".to_string()]);
    namespace.create_namespace(request).await.unwrap();
    // The root table `a$b` and the table `b` in namespace `a` must get different IDs.
    for id in [vec!["a$b"], vec!["a", "b"]] {
        let mut request = CreateTableRequest::new();
        request.id = Some(id.into_iter().map(String::from).collect());
        namespace
            .create_table(request, Bytes::from(create_scalar_table_ipc_data()))
            .await
            .unwrap();
    }

    let mut tables = Vec::new();
    let mut page_token = None;
    loop {
        let request = ListTablesRequest {
            page_token: page_token.clone(),
            limit: Some(1),
            ..Default::default()
        };
        let response = namespace.list_all_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 1);
        tables.extend(response.tables);
        page_token = response.page_token;
        if page_token.is_none() {
            break;
        }
    }
    assert_eq!(tables, vec!["a$b", "a%24b"]);
}

#[tokio::test]
async fn test_list_all_tables_paginates() {
    use lance_namespace::models::ListTablesRequest;

    let (namespace, _temp_dir) = create_test_namespace().await;
    for name in ["alpha", "beta", "gamma"] {
        create_scalar_table(&namespace, name).await;
    }

    let mut tables = Vec::new();
    let mut page_token = None;
    loop {
        let request = ListTablesRequest {
            id: Some(vec![]),
            page_token: page_token.clone(),
            limit: Some(2),
            ..Default::default()
        };
        let response = namespace.list_all_tables(request).await.unwrap();
        assert!(response.tables.len() <= 2);
        tables.extend(response.tables);
        page_token = response.page_token;
        if page_token.is_none() {
            break;
        }
    }
    assert_eq!(tables, vec!["alpha", "beta", "gamma"]);
}

#[tokio::test]
async fn test_restore_table() {
    use lance_namespace::models::RestoreTableRequest;

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;

    // Create a second version by creating a scalar index (this adds a new version)
    create_scalar_index(&namespace, "users", "users_id_idx").await;

    let dataset = open_dataset(&namespace, "users").await;
    let current_version = dataset.version().version;
    assert!(current_version >= 2, "Should have at least 2 versions");

    // Restore to version 1
    let mut restore_req = RestoreTableRequest::new(1);
    restore_req.id = Some(vec!["users".to_string()]);
    let response = namespace.restore_table(restore_req).await.unwrap();

    // transaction_id should be present (the restore operation)
    assert!(
        response.transaction_id.is_some(),
        "restore_table should return a transaction_id"
    );

    // Verify the dataset now has a new version (restore creates a new version)
    let dataset_after = open_dataset(&namespace, "users").await;
    assert!(
        dataset_after.version().version > current_version,
        "Restore should create a new version"
    );
}

#[tokio::test]
async fn test_alter_table_add_columns() {
    use lance_namespace::models::{
        AddColumnsEntry, AlterTableAddColumnsRequest, DescribeTableRequest,
    };

    let (namespace, _temp_dir) = create_test_namespace().await;

    // Create a table
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut create_request = CreateTableRequest::new();
    create_request.id = Some(vec!["test_table".to_string()]);
    namespace
        .create_table(create_request, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Add a new column
    let mut new_col = AddColumnsEntry::new("doubled_id".to_string());
    new_col.expression = Some(Some("id * 2".to_string()));
    let mut add_request = AlterTableAddColumnsRequest::new(vec![new_col]);
    add_request.id = Some(vec!["test_table".to_string()]);

    let response = namespace
        .alter_table_add_columns(add_request)
        .await
        .unwrap();
    assert!(
        response.version > 1,
        "Version should increment after adding columns"
    );

    // Verify via describe_table
    let mut describe_request = DescribeTableRequest::new();
    describe_request.id = Some(vec!["test_table".to_string()]);
    describe_request.load_detailed_metadata = Some(true);
    let describe_response = namespace.describe_table(describe_request).await.unwrap();
    assert!(describe_response.schema.is_some());

    let resp_schema = describe_response.schema.unwrap();
    let field_names: Vec<&str> = resp_schema.fields.iter().map(|f| f.name.as_str()).collect();
    assert!(
        field_names.contains(&"doubled_id"),
        "Column 'doubled_id' should exist, got: {:?}",
        field_names
    );
}

#[tokio::test]
async fn test_update_table_schema_metadata() {
    use lance_namespace::models::UpdateTableSchemaMetadataRequest;

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "products").await;

    let mut metadata = HashMap::new();
    metadata.insert("owner".to_string(), "team_a".to_string());
    metadata.insert("version".to_string(), "1.0".to_string());

    let mut req = UpdateTableSchemaMetadataRequest::new();
    req.id = Some(vec!["products".to_string()]);
    req.metadata = Some(metadata.clone());

    let response = namespace.update_table_schema_metadata(req).await.unwrap();

    assert!(response.metadata.is_some());
    let returned = response.metadata.unwrap();
    assert_eq!(returned.get("owner"), Some(&"team_a".to_string()));
    assert_eq!(returned.get("version"), Some(&"1.0".to_string()));
    assert!(
        response.transaction_id.is_some(),
        "update_table_schema_metadata should return a transaction_id"
    );
}

#[tokio::test]
async fn test_alter_table_add_columns_missing_id() {
    use lance_namespace::models::{AddColumnsEntry, AlterTableAddColumnsRequest};

    let (namespace, _temp_dir) = create_test_namespace().await;

    let new_col = AddColumnsEntry::new("col".to_string());
    let request = AlterTableAddColumnsRequest::new(vec![new_col]);
    let result = namespace.alter_table_add_columns(request).await;
    assert!(result.is_err(), "Should fail when table ID is missing");
}

#[tokio::test]
async fn test_alter_table_alter_columns_rename() {
    use lance_namespace::models::{
        AlterColumnsEntry, AlterTableAlterColumnsRequest, DescribeTableRequest,
    };

    let (namespace, _temp_dir) = create_test_namespace().await;

    // Create a table
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut create_request = CreateTableRequest::new();
    create_request.id = Some(vec!["test_table".to_string()]);
    namespace
        .create_table(create_request, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Rename "name" to "full_name"
    let mut entry = AlterColumnsEntry::new("name".to_string());
    entry.rename = Some(Some("full_name".to_string()));
    let mut alter_request = AlterTableAlterColumnsRequest::new(vec![entry]);
    alter_request.id = Some(vec!["test_table".to_string()]);

    let response = namespace
        .alter_table_alter_columns(alter_request)
        .await
        .unwrap();
    assert!(
        response.version > 1,
        "Version should increment after altering columns"
    );

    // Verify the rename
    let mut describe_request = DescribeTableRequest::new();
    describe_request.id = Some(vec!["test_table".to_string()]);
    describe_request.load_detailed_metadata = Some(true);
    let describe_response = namespace.describe_table(describe_request).await.unwrap();
    assert!(describe_response.schema.is_some());

    let resp_schema = describe_response.schema.unwrap();
    let field_names: Vec<&str> = resp_schema.fields.iter().map(|f| f.name.as_str()).collect();
    assert!(
        field_names.contains(&"full_name"),
        "Column should be renamed to 'full_name', got: {:?}",
        field_names
    );
    assert!(
        !field_names.contains(&"name"),
        "Old column 'name' should not exist, got: {:?}",
        field_names
    );
}

/// `data_type` is a JSON Arrow type object, as in a table schema. A string that
/// names a type without parameters is accepted too.
#[rstest]
#[tokio::test]
async fn test_alter_table_alter_columns_data_type(#[values(false, true)] manifest_enabled: bool) {
    use arrow::array::{Int64Array, ListArray, StringArray};
    use arrow::datatypes::Float32Type;
    use lance_namespace::models::{AlterColumnsEntry, AlterTableAlterColumnsRequest};

    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .manifest_enabled(manifest_enabled)
        .build()
        .await
        .unwrap();

    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new("name", DataType::Utf8, true),
        Field::new("vector", DataType::List(item.clone()), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(StringArray::from(vec!["a", "b"])),
            Arc::new(ListArray::from_iter_primitive::<Float32Type, _, _>(vec![
                Some(vec![Some(1.0), Some(2.0)]),
                Some(vec![Some(3.0), Some(4.0)]),
            ])),
        ],
    )
    .unwrap();
    let mut request = CreateTableRequest::new();
    request.id = Some(vec!["t".to_string()]);
    let location = namespace
        .create_table(
            request,
            Bytes::from(create_ipc_data_from_batches(schema, vec![batch])),
        )
        .await
        .unwrap()
        .location
        .unwrap();

    let alter = async |alterations: Vec<(&'static str, serde_json::Value)>| {
        let entries = alterations
            .into_iter()
            .map(|(path, data_type)| {
                let mut entry = AlterColumnsEntry::new(path.to_string());
                entry.data_type = Some(data_type);
                entry
            })
            .collect();
        let mut request = AlterTableAlterColumnsRequest::new(entries);
        request.id = Some(vec!["t".to_string()]);
        namespace.alter_table_alter_columns(request).await
    };

    alter(vec![
        ("id", serde_json::json!({"type": "int64"})),
        ("name", serde_json::json!("large_utf8")),
        (
            "vector",
            serde_json::json!({
                "type": "fixed_size_list",
                "length": 2,
                "fields": [{"name": "item", "nullable": true, "type": {"type": "float32"}}],
            }),
        ),
    ])
    .await
    .unwrap();

    let dataset = Dataset::open(&location).await.unwrap();
    let data = dataset.scan().try_into_batch().await.unwrap();
    let types = data
        .schema()
        .fields()
        .iter()
        .map(|field| field.data_type().clone())
        .collect::<Vec<_>>();
    assert_eq!(
        types,
        vec![
            DataType::Int64,
            DataType::LargeUtf8,
            DataType::FixedSizeList(item, 2),
        ]
    );
    assert_eq!(data["id"].as_ref(), &Int64Array::from(vec![1, 2]));
    let vectors = data["vector"].as_fixed_size_list();
    assert_eq!(
        vectors.values().as_ref(),
        &Float32Array::from(vec![1.0, 2.0, 3.0, 4.0])
    );

    for invalid in [serde_json::json!({"length": 2}), serde_json::json!(64)] {
        let error = alter(vec![("id", invalid)]).await.unwrap_err();
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("column 'id'"), "{error}");
    }
}

#[rstest]
#[case::known_sizes(0)]
#[case::unknown_size(1)]
#[tokio::test]
async fn test_get_table_stats_uses_manifest_file_sizes(#[case] unknown_sizes: usize) {
    table_stats::assert_manifest_file_sizes(unknown_sizes).await;
}

#[tokio::test]
async fn test_get_table_stats() {
    use lance_namespace::models::{CountTableRowsRequest, GetTableStatsRequest};

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "items").await;
    create_scalar_index(&namespace, "items", "items_id_idx").await;

    let mut req = GetTableStatsRequest::new();
    req.id = Some(vec!["items".to_string()]);

    let response = namespace.get_table_stats(req.clone()).await.unwrap();
    assert_eq!(response.num_rows, 3);
    assert_eq!(response.num_indices, 1);

    // Stats and row counts read the branch the request names, and a
    // version resolves on that branch.
    let branch = create_branch_with_commits(&namespace, "items", "exp", 1).await;
    req.branch = Some("exp".to_string());
    let response = namespace.get_table_stats(req).await.unwrap();
    assert_eq!(response.num_rows, 5);
    assert_eq!(
        response.total_bytes as u64,
        branch.manifest().summary().total_files_size
    );

    let versions = list_versions(&namespace, "items", Some("exp")).await;
    let branch_latest = versions.unwrap().iter().map(|v| v.version).max();
    let count = |branch: Option<&str>, version: Option<i64>| CountTableRowsRequest {
        id: Some(vec!["items".to_string()]),
        branch: branch.map(str::to_string),
        version,
        ..Default::default()
    };
    let on_main = namespace.count_table_rows(count(None, None)).await;
    assert_eq!(on_main.unwrap(), 3);
    let on_branch = namespace.count_table_rows(count(Some("exp"), None)).await;
    assert_eq!(on_branch.unwrap(), 5);
    let at_version = count(Some("exp"), branch_latest);
    assert_eq!(namespace.count_table_rows(at_version).await.unwrap(), 5);
    let missing_on_main = count(None, branch_latest);
    assert!(namespace.count_table_rows(missing_on_main).await.is_err());
}

#[tokio::test]
async fn test_get_table_stats_excludes_deleted_rows() {
    use lance_namespace::models::{DeleteFromTableRequest, GetTableStatsRequest};

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "items").await;
    namespace
        .delete_from_table(DeleteFromTableRequest {
            id: Some(vec!["items".to_string()]),
            predicate: "id = 1".to_string(),
            ..Default::default()
        })
        .await
        .unwrap();

    let mut req = GetTableStatsRequest::new();
    req.id = Some(vec!["items".to_string()]);
    let response = namespace.get_table_stats(req).await.unwrap();
    assert_eq!(response.num_rows, 2);
    assert_eq!(response.fragment_stats.num_fragments, 1);
    assert_eq!(response.fragment_stats.lengths.max, 2);
    let dataset = open_dataset(&namespace, "items").await;
    assert_eq!(dataset.count_deleted_rows().await.unwrap(), 1);
}

#[tokio::test]
async fn test_get_table_stats_fails_when_a_fragment_cannot_be_counted() {
    use lance_namespace::models::GetTableStatsRequest;

    fn copy_dir(from: &std::path::Path, to: &std::path::Path) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_dir() {
                copy_dir(&entry.path(), &to.join(entry.file_name()));
            } else {
                std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
            }
        }
    }

    // Lance 0.7.5 wrote deletion files without their row count, so counting the fragment's
    // rows reads the deletion file. Removing that file makes the count fail.
    let (namespace, temp_dir) = create_test_namespace().await;
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../test_data/v0.7.5/with_deletions");
    let table_path = temp_dir.join("legacy.lance");
    copy_dir(&source, &table_path);
    std::fs::remove_dir_all(table_path.join("_deletions")).unwrap();

    let mut req = GetTableStatsRequest::new();
    req.id = Some(vec!["legacy".to_string()]);
    let err = namespace.get_table_stats(req).await.unwrap_err();
    assert!(
        err.to_string().contains("Failed to count fragment rows"),
        "{err}"
    );
}

#[tokio::test]
async fn test_explain_table_query_plan() {
    use lance_namespace::models::QueryTableRequestVector;
    use lance_namespace::models::{ExplainTableQueryPlanRequest, QueryTableRequest};

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "catalog").await;

    let mut query = QueryTableRequest::new(1, QueryTableRequestVector::new());
    query.filter = Some("id > 1".to_string());
    query.columns = Some(Box::new(QueryTableRequestColumns {
        column_names: Some(vec!["id".to_string(), "name".to_string()]),
        column_aliases: None,
    }));
    query.with_row_id = Some(true);

    let mut req = ExplainTableQueryPlanRequest::new(query);
    req.id = Some(vec!["catalog".to_string()]);

    let plan_str = namespace.explain_table_query_plan(req).await.unwrap();
    assert_plan_contains_all(
        &plan_str,
        &[
            "ProjectionExec: expr=[id@0 as id, name@2 as name",
            "projection=[name], source=stream(_rowid)",
            "LanceRead: uri=",
            "projection=[id]",
            "row_id=true, row_addr=false",
            "full_filter=id > Int32(1)",
            "refine_filter=id > Int32(1)",
        ],
        "Filtered explain plan should preserve late materialization and filter pushdown",
    );
}

/// A namespace with directory listing over tables written without a manifest.
async fn create_listed_tables_namespace(
    root: &str,
    migration_enabled: bool,
    table_names: &[&str],
) -> DirectoryNamespace {
    let directory_only = DirectoryNamespaceBuilder::new(root)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();
    for table_name in table_names {
        create_scalar_table(&directory_only, table_name).await;
    }
    DirectoryNamespaceBuilder::new(root)
        .dir_listing_to_manifest_migration_enabled(migration_enabled)
        .build()
        .await
        .unwrap()
}

fn column_names(dataset: &Dataset) -> Vec<&str> {
    dataset
        .schema()
        .fields
        .iter()
        .map(|field| field.name.as_str())
        .collect()
}

#[rstest]
#[tokio::test]
async fn test_alter_columns_of_table_missing_from_manifest(
    #[values(false, true)] migration_enabled: bool,
) {
    use lance_namespace::models::{
        AddColumnsEntry, AlterColumnsEntry, AlterTableAddColumnsRequest,
        AlterTableAlterColumnsRequest, AlterTableDropColumnsRequest,
    };

    let temp_dir = TempStdDir::default();
    let namespace =
        create_listed_tables_namespace(temp_dir.to_str().unwrap(), migration_enabled, &["users"])
            .await;
    let id = Some(vec!["users".to_string()]);

    let mut column = AddColumnsEntry::new("doubled".to_string());
    column.expression = Some(Some("id * 2".to_string()));
    let mut request = AlterTableAddColumnsRequest::new(vec![column]);
    request.id = id.clone();
    let response = namespace.alter_table_add_columns(request).await.unwrap();
    assert_eq!(response.version, 2);
    let dataset = open_dataset(&namespace, "users").await;
    assert_eq!(column_names(&dataset), ["id", "name", "doubled"]);
    let doubled = dataset
        .count_rows(Some("doubled = id * 2".to_string()))
        .await
        .unwrap();
    assert_eq!(doubled, 3);

    let mut column = AlterColumnsEntry::new("name".to_string());
    column.rename = Some(Some("full_name".to_string()));
    let mut request = AlterTableAlterColumnsRequest::new(vec![column]);
    request.id = id.clone();
    let response = namespace.alter_table_alter_columns(request).await.unwrap();
    assert_eq!(response.version, 3);
    let dataset = open_dataset(&namespace, "users").await;
    assert_eq!(column_names(&dataset), ["id", "full_name", "doubled"]);

    let mut request = AlterTableDropColumnsRequest::new(vec!["doubled".to_string()]);
    request.id = id.clone();
    let response = namespace.alter_table_drop_columns(request).await.unwrap();
    assert_eq!(response.version, 4);
    let dataset = open_dataset(&namespace, "users").await;
    assert_eq!(column_names(&dataset), ["id", "full_name"]);

    // A bad request stays a bad request on this path.
    let mut request = AlterTableDropColumnsRequest::new(vec!["missing".to_string()]);
    request.id = id;
    let error = namespace
        .alter_table_drop_columns(request)
        .await
        .unwrap_err();
    assert_eq!(mutation_error_code(error), ErrorCode::InvalidInput);
}

/// The manifest can register a root name at another table's location. The change
/// goes to the table that reads of that name return.
#[rstest]
#[case::directory_first(false, "users")]
#[case::manifest_first(true, "other")]
#[tokio::test]
async fn test_alter_columns_changes_the_table_that_reads_resolve(
    #[case] migration_enabled: bool,
    #[case] read_table: &str,
) {
    use lance_namespace::models::{AlterTableDropColumnsRequest, RegisterTableRequest};

    let temp_dir = TempStdDir::default();
    let root = temp_dir.to_str().unwrap();
    let namespace =
        create_listed_tables_namespace(root, migration_enabled, &["users", "other"]).await;
    let mut request = RegisterTableRequest::new("other.lance".to_string());
    request.id = Some(vec!["users".to_string()]);
    namespace.register_table(request).await.unwrap();

    let mut request = AlterTableDropColumnsRequest::new(vec!["name".to_string()]);
    request.id = Some(vec!["users".to_string()]);
    namespace.alter_table_drop_columns(request).await.unwrap();

    let dataset = open_dataset(&namespace, "users").await;
    assert_eq!(column_names(&dataset), ["id"]);
    for table in ["users", "other"] {
        let dataset = Dataset::open(&format!("{root}/{table}.lance"))
            .await
            .unwrap();
        let expected: &[&str] = if table == read_table {
            &["id"]
        } else {
            &["id", "name"]
        };
        assert_eq!(column_names(&dataset), expected, "{table}");
    }
}

#[tokio::test]
async fn test_manifest_first_listing_deduplicates_table_names() {
    use lance_namespace::models::RegisterTableRequest;

    let temp_dir = TempStdDir::default();
    let root = temp_dir.to_str().unwrap();
    let namespace = create_listed_tables_namespace(root, true, &["a", "users", "other"]).await;

    // Both a manifest entry and the directory listing can expose "users".
    let mut request = RegisterTableRequest::new("other.lance".to_string());
    request.id = Some(vec!["users".to_string()]);
    namespace.register_table(request).await.unwrap();

    // There are exactly two distinct visible names, so a limit of two must
    // not produce a continuation token.
    for limit in [None, Some(2)] {
        let mut request = ListTablesRequest::new();
        request.id = Some(vec![]);
        request.limit = limit;

        let listed = namespace.list_tables(request.clone()).await.unwrap();
        let all = namespace.list_all_tables(request).await.unwrap();
        for response in [listed, all] {
            assert_eq!(response.tables, ["a", "users"]);
            assert_eq!(response.page_token, None);
        }
    }
}

#[tokio::test]
async fn test_manifest_first_listing_filters_declared_tables_by_location() {
    use lance_namespace::models::{DeclareTableRequest, RegisterTableRequest};

    let temp_dir = TempStdDir::default();
    let root = temp_dir.to_str().unwrap();
    let namespace = create_listed_tables_namespace(root, true, &["other"]).await;
    let mut register = RegisterTableRequest::new("other.lance".to_string());
    register.id = Some(vec!["users".to_string()]);
    namespace.register_table(register).await.unwrap();

    // The alias is readable even though there is no users.lance directory.
    let mut describe = DescribeTableRequest::new();
    describe.id = Some(vec!["users".to_string()]);
    describe.load_detailed_metadata = Some(true);
    assert_eq!(
        namespace.describe_table(describe).await.unwrap().version,
        Some(1)
    );

    let request = ListTablesRequest {
        id: Some(vec![]),
        include_declared: Some(false),
        ..Default::default()
    };
    assert_eq!(
        namespace
            .list_all_tables(request.clone())
            .await
            .unwrap()
            .tables,
        ["users"]
    );
    assert_eq!(
        namespace.list_tables(request).await.unwrap().tables,
        ["users"]
    );

    // Both manifest declarations and directory-only declarations should still
    // be hidden when include_declared is false, while a directory-only
    // written table remains visible.
    let mut declare = DeclareTableRequest::new();
    declare.id = Some(vec!["pending_manifest".to_string()]);
    namespace.declare_table(declare).await.unwrap();
    let directory_only = DirectoryNamespaceBuilder::new(root)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();
    create_scalar_table(&directory_only, "plain").await;
    let mut declare = DeclareTableRequest::new();
    declare.id = Some(vec!["pending_dir".to_string()]);
    directory_only.declare_table(declare).await.unwrap();

    for (include_declared, expected) in [
        (false, vec!["plain", "users"]),
        (
            true,
            vec!["pending_dir", "pending_manifest", "plain", "users"],
        ),
    ] {
        let request = ListTablesRequest {
            id: Some(vec![]),
            include_declared: Some(include_declared),
            ..Default::default()
        };
        let all = namespace.list_all_tables(request.clone()).await.unwrap();
        let listed = namespace.list_tables(request).await.unwrap();
        assert_eq!(all.tables, expected);
        assert_eq!(listed.tables, all.tables);
    }
}

#[tokio::test]
async fn test_alter_table_alter_columns_missing_id() {
    use lance_namespace::models::{AlterColumnsEntry, AlterTableAlterColumnsRequest};

    let (namespace, _temp_dir) = create_test_namespace().await;

    let entry = AlterColumnsEntry::new("name".to_string());
    let request = AlterTableAlterColumnsRequest::new(vec![entry]);
    let result = namespace.alter_table_alter_columns(request).await;
    assert!(result.is_err(), "Should fail when table ID is missing");
}

#[tokio::test]
async fn test_alter_table_drop_columns() {
    use lance_namespace::models::{AlterTableDropColumnsRequest, DescribeTableRequest};

    let (namespace, _temp_dir) = create_test_namespace().await;

    // Create a table
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut create_request = CreateTableRequest::new();
    create_request.id = Some(vec!["test_table".to_string()]);
    namespace
        .create_table(create_request, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Drop the "name" column
    let mut drop_request = AlterTableDropColumnsRequest::new(vec!["name".to_string()]);
    drop_request.id = Some(vec!["test_table".to_string()]);

    let response = namespace
        .alter_table_drop_columns(drop_request)
        .await
        .unwrap();
    assert!(
        response.version > 1,
        "Version should increment after dropping columns"
    );

    // Verify column was dropped
    let mut describe_request = DescribeTableRequest::new();
    describe_request.id = Some(vec!["test_table".to_string()]);
    describe_request.load_detailed_metadata = Some(true);
    let describe_response = namespace.describe_table(describe_request).await.unwrap();
    assert!(describe_response.schema.is_some());

    let resp_schema = describe_response.schema.unwrap();
    let field_names: Vec<&str> = resp_schema.fields.iter().map(|f| f.name.as_str()).collect();
    assert!(
        !field_names.contains(&"name"),
        "Column 'name' should be dropped, got: {:?}",
        field_names
    );
    assert!(
        field_names.contains(&"id"),
        "Column 'id' should still exist, got: {:?}",
        field_names
    );
}

#[tokio::test]
async fn test_analyze_table_query_plan() {
    use lance_namespace::models::AnalyzeTableQueryPlanRequest;
    use lance_namespace::models::QueryTableRequestVector;

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "catalog").await;

    let mut req = AnalyzeTableQueryPlanRequest::new(1, QueryTableRequestVector::new());
    req.id = Some(vec!["catalog".to_string()]);
    req.filter = Some("id > 0".to_string());
    req.columns = Some(Box::new(QueryTableRequestColumns {
        column_names: Some(vec!["id".to_string(), "name".to_string()]),
        column_aliases: None,
    }));
    req.with_row_id = Some(true);

    let analysis_str = namespace.analyze_table_query_plan(req).await.unwrap();
    assert_plan_contains_all(
        &analysis_str,
        &[
            "AnalyzeExec verbose=true",
            "ProjectionExec: elapsed=",
            "expr=[id@0 as id, name@2 as name",
            "projection=[name], source=stream(_rowid)",
            "LanceRead: elapsed=",
            "projection=[id]",
            "row_id=true, row_addr=false",
            "full_filter=id > Int32(0)",
            "refine_filter=id > Int32(0)",
            "metrics=[output_rows=",
        ],
        "Filtered analyze plan should preserve late materialization and filter pushdown",
    );
}

#[tokio::test]
async fn test_alter_table_drop_columns_missing_id() {
    use lance_namespace::models::AlterTableDropColumnsRequest;

    let (namespace, _temp_dir) = create_test_namespace().await;

    let request = AlterTableDropColumnsRequest::new(vec!["col".to_string()]);
    let result = namespace.alter_table_drop_columns(request).await;
    assert!(result.is_err(), "Should fail when table ID is missing");
}

#[tokio::test]
async fn test_alter_table_drop_columns_nonexistent_table() {
    use lance_namespace::models::AlterTableDropColumnsRequest;

    let (namespace, _temp_dir) = create_test_namespace().await;

    let mut request = AlterTableDropColumnsRequest::new(vec!["col".to_string()]);
    request.id = Some(vec!["nonexistent".to_string()]);
    let result = namespace.alter_table_drop_columns(request).await;
    assert!(result.is_err(), "Should fail when table does not exist");
}

#[tokio::test]
async fn test_alter_transaction_set_status() {
    use lance_namespace::models::{
        AlterTransactionAction, AlterTransactionRequest, AlterTransactionSetStatus,
        DescribeTransactionRequest,
    };

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;
    let txn_id = create_scalar_index(&namespace, "users", "users_id_idx")
        .await
        .expect("create_scalar_index should return a transaction id");

    // First verify the transaction exists
    let describe_resp = namespace
        .describe_transaction(DescribeTransactionRequest {
            id: Some(vec!["users".to_string(), txn_id.clone()]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(describe_resp.status, "SUCCEEDED");

    // Alter the transaction status
    let response = namespace
        .alter_transaction(AlterTransactionRequest {
            id: Some(vec!["users".to_string(), txn_id.clone()]),
            actions: vec![AlterTransactionAction {
                set_status_action: Some(Box::new(AlterTransactionSetStatus {
                    status: Some("Canceled".to_string()),
                })),
                set_property_action: None,
                unset_property_action: None,
            }],
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(response.status, "Canceled");
    assert!(response.properties.is_some());
    let props = response.properties.unwrap();
    assert_eq!(props.get("uuid"), Some(&txn_id));
    assert_eq!(props.get("operation"), Some(&"CreateIndex".to_string()));
}

#[tokio::test]
async fn test_alter_transaction_set_property() {
    use lance_namespace::models::{
        AlterTransactionAction, AlterTransactionRequest, AlterTransactionSetProperty,
    };

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;
    let txn_id = create_scalar_index(&namespace, "users", "users_id_idx")
        .await
        .expect("create_scalar_index should return a transaction id");

    let response = namespace
        .alter_transaction(AlterTransactionRequest {
            id: Some(vec!["users".to_string(), txn_id.clone()]),
            actions: vec![AlterTransactionAction {
                set_status_action: None,
                set_property_action: Some(Box::new(AlterTransactionSetProperty {
                    key: Some("custom_key".to_string()),
                    value: Some("custom_value".to_string()),
                    mode: None,
                })),
                unset_property_action: None,
            }],
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(response.status, "SUCCEEDED");
    let props = response.properties.unwrap();
    assert_eq!(props.get("custom_key"), Some(&"custom_value".to_string()));
}

#[tokio::test]
async fn test_alter_transaction_set_property_fail_mode() {
    use lance_namespace::models::{
        AlterTransactionAction, AlterTransactionRequest, AlterTransactionSetProperty,
    };

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;
    let txn_id = create_scalar_index(&namespace, "users", "users_id_idx")
        .await
        .expect("create_scalar_index should return a transaction id");

    // First, set a non-reserved property so it exists in the sidecar.
    namespace
        .alter_transaction(AlterTransactionRequest {
            id: Some(vec!["users".to_string(), txn_id.clone()]),
            actions: vec![AlterTransactionAction {
                set_status_action: None,
                set_property_action: Some(Box::new(AlterTransactionSetProperty {
                    key: Some("custom_key".to_string()),
                    value: Some("initial_value".to_string()),
                    mode: None,
                })),
                unset_property_action: None,
            }],
            ..Default::default()
        })
        .await
        .unwrap();

    // Now try to set the same property again with Fail mode, which must
    // exercise the mode='Fail' branch (not the reserved-key guard).
    let result = namespace
        .alter_transaction(AlterTransactionRequest {
            id: Some(vec!["users".to_string(), txn_id.clone()]),
            actions: vec![AlterTransactionAction {
                set_status_action: None,
                set_property_action: Some(Box::new(AlterTransactionSetProperty {
                    key: Some("custom_key".to_string()),
                    value: Some("new_value".to_string()),
                    mode: Some("Fail".to_string()),
                })),
                unset_property_action: None,
            }],
            ..Default::default()
        })
        .await;
    assert!(result.is_err());
}

#[tokio::test]
async fn test_alter_transaction_unset_property() {
    use lance_namespace::models::{
        AlterTransactionAction, AlterTransactionRequest, AlterTransactionSetProperty,
        AlterTransactionUnsetProperty,
    };

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;
    let txn_id = create_scalar_index(&namespace, "users", "users_id_idx")
        .await
        .expect("create_scalar_index should return a transaction id");

    // First set a custom property, then unset it
    let response = namespace
        .alter_transaction(AlterTransactionRequest {
            id: Some(vec!["users".to_string(), txn_id.clone()]),
            actions: vec![
                AlterTransactionAction {
                    set_status_action: None,
                    set_property_action: Some(Box::new(AlterTransactionSetProperty {
                        key: Some("temp_key".to_string()),
                        value: Some("temp_value".to_string()),
                        mode: None,
                    })),
                    unset_property_action: None,
                },
                AlterTransactionAction {
                    set_status_action: None,
                    set_property_action: None,
                    unset_property_action: Some(Box::new(AlterTransactionUnsetProperty {
                        key: Some("temp_key".to_string()),
                        mode: None,
                    })),
                },
            ],
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(response.status, "SUCCEEDED");
    let props = response.properties.unwrap();
    assert!(!props.contains_key("temp_key"));
}

#[tokio::test]
async fn test_alter_transaction_invalid_status() {
    use lance_namespace::models::{
        AlterTransactionAction, AlterTransactionRequest, AlterTransactionSetStatus,
    };

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;
    let txn_id = create_scalar_index(&namespace, "users", "users_id_idx")
        .await
        .expect("create_scalar_index should return a transaction id");

    let result = namespace
        .alter_transaction(AlterTransactionRequest {
            id: Some(vec!["users".to_string(), txn_id.clone()]),
            actions: vec![AlterTransactionAction {
                set_status_action: Some(Box::new(AlterTransactionSetStatus {
                    status: Some("InvalidStatus".to_string()),
                })),
                set_property_action: None,
                unset_property_action: None,
            }],
            ..Default::default()
        })
        .await;
    assert!(result.is_err());
}

#[tokio::test]
async fn test_alter_transaction_not_found() {
    use lance_namespace::models::{
        AlterTransactionAction, AlterTransactionRequest, AlterTransactionSetStatus,
    };

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;

    // Try to alter a non-existent transaction
    let result = namespace
        .alter_transaction(AlterTransactionRequest {
            id: Some(vec!["users".to_string(), "non_existent_txn".to_string()]),
            actions: vec![AlterTransactionAction {
                set_status_action: Some(Box::new(AlterTransactionSetStatus {
                    status: Some("Canceled".to_string()),
                })),
                set_property_action: None,
                unset_property_action: None,
            }],
            ..Default::default()
        })
        .await;
    assert!(result.is_err());
}

#[tokio::test]
async fn test_alter_transaction_missing_id() {
    use lance_namespace::models::{
        AlterTransactionAction, AlterTransactionRequest, AlterTransactionSetStatus,
    };

    let (namespace, _temp_dir) = create_test_namespace().await;

    // Try with missing id
    let result = namespace
        .alter_transaction(AlterTransactionRequest {
            id: None,
            actions: vec![AlterTransactionAction {
                set_status_action: Some(Box::new(AlterTransactionSetStatus {
                    status: Some("Canceled".to_string()),
                })),
                set_property_action: None,
                unset_property_action: None,
            }],
            ..Default::default()
        })
        .await;
    assert!(result.is_err());

    // Try with insufficient id parts
    let result = namespace
        .alter_transaction(AlterTransactionRequest {
            id: Some(vec!["users".to_string()]),
            actions: vec![AlterTransactionAction {
                set_status_action: Some(Box::new(AlterTransactionSetStatus {
                    status: Some("Canceled".to_string()),
                })),
                set_property_action: None,
                unset_property_action: None,
            }],
            ..Default::default()
        })
        .await;
    assert!(result.is_err());
}

#[tokio::test]
async fn test_alter_transaction_persists_changes() {
    use lance_namespace::models::{
        AlterTransactionAction, AlterTransactionRequest, AlterTransactionSetProperty,
        AlterTransactionSetStatus, DescribeTransactionRequest,
    };

    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "users").await;
    let transaction_id = create_scalar_index(&namespace, "users", "users_id_idx").await;

    let txn_id = transaction_id.expect("scalar index should produce a transaction id");

    // Alter status and set a custom property.
    namespace
        .alter_transaction(AlterTransactionRequest {
            id: Some(vec!["users".to_string(), txn_id.clone()]),
            actions: vec![
                AlterTransactionAction {
                    set_status_action: Some(Box::new(AlterTransactionSetStatus {
                        status: Some("Canceled".to_string()),
                    })),
                    set_property_action: None,
                    unset_property_action: None,
                },
                AlterTransactionAction {
                    set_status_action: None,
                    set_property_action: Some(Box::new(AlterTransactionSetProperty {
                        key: Some("owner".to_string()),
                        value: Some("alice".to_string()),
                        mode: None,
                    })),
                    unset_property_action: None,
                },
            ],
            ..Default::default()
        })
        .await
        .unwrap();

    // The changes must survive across a fresh describe_transaction call,
    // proving the alteration was persisted to the transaction file.
    let describe_resp = namespace
        .describe_transaction(DescribeTransactionRequest {
            id: Some(vec!["users".to_string(), txn_id.clone()]),
            ..Default::default()
        })
        .await
        .unwrap();
    let props = describe_resp.properties.expect("properties should be set");
    assert_eq!(props.get("owner"), Some(&"alice".to_string()));
    // The internal `_status` marker should not leak into the response but
    // must be present on disk so subsequent alter_transaction calls can
    // observe the previously set status.
    assert!(!props.contains_key("_status"));

    let follow_up = namespace
        .alter_transaction(AlterTransactionRequest {
            id: Some(vec!["users".to_string(), txn_id.clone()]),
            actions: vec![],
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(follow_up.status, "Canceled");
    let follow_up_props = follow_up.properties.unwrap();
    assert_eq!(follow_up_props.get("owner"), Some(&"alice".to_string()));
}

/// Forwards table lookups to a directory namespace and records whether each
/// asked for vended credentials.
#[derive(Debug)]
struct VendRecordingNamespace {
    inner: DirectoryNamespace,
    vend_credentials: std::sync::Mutex<Vec<(&'static str, Option<bool>)>>,
}

#[async_trait]
impl LanceNamespace for VendRecordingNamespace {
    async fn declare_table(
        &self,
        request: DeclareTableRequest,
    ) -> lance_core::Result<DeclareTableResponse> {
        let vend = request.vend_credentials;
        self.vend_credentials
            .lock()
            .unwrap()
            .push(("declare_table", vend));
        self.inner.declare_table(request).await
    }

    async fn describe_table(
        &self,
        request: DescribeTableRequest,
    ) -> lance_core::Result<DescribeTableResponse> {
        let vend = request.vend_credentials;
        self.vend_credentials
            .lock()
            .unwrap()
            .push(("describe_table", vend));
        self.inner.describe_table(request).await
    }

    fn namespace_id(&self) -> String {
        self.inner.namespace_id()
    }
}

/// Every write mode asks the namespace for vended credentials, as opening a
/// table does: a server that vends only when asked would otherwise return no
/// storage options, and the write could not reach the table's storage.
#[tokio::test]
async fn test_write_into_namespace_requests_vended_credentials() {
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;

    let (inner, _temp_dir) = create_test_namespace().await;
    let namespace = Arc::new(VendRecordingNamespace {
        inner,
        vend_credentials: Default::default(),
    });
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    for mode in [WriteMode::Create, WriteMode::Append, WriteMode::Overwrite] {
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1, 2]))])
                .unwrap();
        Dataset::write_into_namespace(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            namespace.clone(),
            vec!["t".to_string()],
            Some(WriteParams {
                mode,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }

    let requests = namespace.vend_credentials.lock().unwrap().clone();
    let operations = requests.iter().map(|(op, _)| *op).collect::<Vec<_>>();
    assert!(
        operations.contains(&"declare_table") && operations.contains(&"describe_table"),
        "{requests:?}"
    );
    assert!(
        requests.iter().all(|(_, vend)| *vend == Some(true)),
        "every table lookup must request vended credentials: {requests:?}"
    );
}

#[tokio::test]
async fn test_insert_into_table_narrows_decimal128_top_level_and_nested() {
    use arrow::array::{
        Array, ArrayRef, Decimal32Array, Decimal64Array, Decimal128Array, Int32Array, StructArray,
        cast::AsArray,
        types::{Decimal32Type, Decimal64Type, Int32Type},
    };
    use arrow::buffer::NullBuffer;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use futures::TryStreamExt;
    use lance::dataset::WriteParams;
    use lance::dataset::builder::DatasetBuilder;
    use lance_namespace::error::{ErrorCode, NamespaceError};
    use lance_namespace::models::{
        CreateTableBranchRequest, DeclareTableRequest, InsertIntoTableRequest,
        MergeInsertIntoTableRequest,
    };

    let (namespace, _temp_dir) = create_test_namespace().await;
    let table_id = vec!["decimal_insert".to_string()];

    let declared = namespace
        .declare_table(DeclareTableRequest {
            id: Some(table_id.clone()),
            ..Default::default()
        })
        .await
        .unwrap();
    let location = declared.location.unwrap();

    let nested_target_type =
        DataType::Struct(vec![Field::new("d", DataType::Decimal64(18, 2), true)].into());
    let target_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("amount", DataType::Decimal32(9, 2), true),
        Field::new("nested", nested_target_type.clone(), true),
    ]));
    let seed_nested = StructArray::from(vec![(
        Arc::new(Field::new("d", DataType::Decimal64(18, 2), true)),
        Arc::new(
            Decimal64Array::from(vec![Some(1000)])
                .with_precision_and_scale(18, 2)
                .unwrap(),
        ) as ArrayRef,
    )]);
    let seed_batch = RecordBatch::try_new(
        target_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(
                Decimal32Array::from(vec![Some(125)])
                    .with_precision_and_scale(9, 2)
                    .unwrap(),
            ),
            Arc::new(seed_nested),
        ],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(seed_batch)], target_schema.clone()),
        &location,
        Some(WriteParams {
            data_storage_version: Some("2.3".parse().unwrap()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let make_decimal128_batch =
        |rows: Vec<(i32, Option<i128>, Option<Option<i128>>)>| -> RecordBatch {
            let nested_src_type =
                DataType::Struct(vec![Field::new("d", DataType::Decimal128(38, 2), true)].into());
            let src_schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("amount", DataType::Decimal128(38, 2), true),
                Field::new("nested", nested_src_type, true),
            ]));
            let ids: Vec<i32> = rows.iter().map(|(id, _, _)| *id).collect();
            let amounts: Vec<Option<i128>> = rows.iter().map(|(_, amt, _)| *amt).collect();
            let struct_validity: Vec<bool> = rows.iter().map(|(_, _, n)| n.is_some()).collect();
            let nested_vals: Vec<Option<i128>> = rows.iter().map(|(_, _, n)| n.flatten()).collect();
            let nested = StructArray::new(
                vec![Arc::new(Field::new("d", DataType::Decimal128(38, 2), true))].into(),
                vec![Arc::new(
                    Decimal128Array::from(nested_vals)
                        .with_precision_and_scale(38, 2)
                        .unwrap(),
                ) as ArrayRef],
                Some(NullBuffer::from(struct_validity)),
            );
            RecordBatch::try_new(
                src_schema,
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(
                        Decimal128Array::from(amounts)
                            .with_precision_and_scale(38, 2)
                            .unwrap(),
                    ),
                    Arc::new(nested),
                ],
            )
            .unwrap()
        };
    let make_decimal128_ipc = |batches: Vec<RecordBatch>| -> bytes::Bytes {
        let schema = batches[0].schema();
        bytes::Bytes::from(create_ipc_data_from_batches(schema, batches))
    };

    // Default mode (None => append) narrows multi-batch IPC including NULL top-level & nested values.
    let resp = namespace
        .insert_into_table(
            InsertIntoTableRequest {
                id: Some(table_id.clone()),
                mode: None,
                ..Default::default()
            },
            make_decimal128_ipc(vec![
                make_decimal128_batch(vec![(2, Some(-250), Some(Some(2000)))]),
                make_decimal128_batch(vec![(3, None, None), (4, Some(50), Some(None))]),
            ]),
        )
        .await
        .unwrap();
    assert_eq!(resp.num_inserted_rows, Some(3));
    assert_eq!(resp.version, Some(2));

    let collect_rows = |batches: &[RecordBatch]| -> Vec<(i32, Option<i32>, Option<Option<i64>>)> {
        let mut rows = Vec::new();
        for batch in batches {
            let ids = batch["id"].as_primitive::<Int32Type>();
            let amounts = batch["amount"].as_primitive::<Decimal32Type>();
            let nested_struct = batch["nested"].as_struct();
            let nested_d = nested_struct
                .column_by_name("d")
                .unwrap()
                .as_primitive::<Decimal64Type>();
            for i in 0..batch.num_rows() {
                let amount = amounts.is_valid(i).then(|| amounts.value(i));
                let nested = nested_struct
                    .is_valid(i)
                    .then(|| nested_d.is_valid(i).then(|| nested_d.value(i)));
                rows.push((ids.value(i), amount, nested));
            }
        }
        rows.sort_unstable();
        rows
    };

    let ds = Dataset::open(&location).await.unwrap();
    let stored = arrow::datatypes::Schema::from(ds.schema());
    assert_eq!(
        stored.field_with_name("amount").unwrap().data_type(),
        &DataType::Decimal32(9, 2)
    );
    assert_eq!(
        stored.field_with_name("nested").unwrap().data_type(),
        &nested_target_type
    );
    let batches: Vec<RecordBatch> = ds
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        collect_rows(&batches),
        vec![
            (1, Some(125), Some(Some(1000))),
            (2, Some(-250), Some(Some(2000))),
            (3, None, None),
            (4, Some(50), Some(None)),
        ]
    );

    // Branch append narrows too, preserving Decimal32/64 types and values on the branch.
    namespace
        .create_table_branch(CreateTableBranchRequest {
            id: Some(table_id.clone()),
            name: "dev".to_string(),
            from_version: Some(2),
            ..Default::default()
        })
        .await
        .unwrap();
    let branch_resp = namespace
        .insert_into_table(
            InsertIntoTableRequest {
                id: Some(table_id.clone()),
                branch: Some("dev".to_string()),
                mode: Some("append".to_string()),
                ..Default::default()
            },
            make_decimal128_ipc(vec![make_decimal128_batch(vec![(
                5,
                Some(350),
                Some(Some(3000)),
            )])]),
        )
        .await
        .unwrap();
    assert_eq!(branch_resp.num_inserted_rows, Some(1));
    let branch_ds = DatasetBuilder::from_uri(&location)
        .with_branch("dev", None)
        .load()
        .await
        .unwrap();
    let branch_stored = arrow::datatypes::Schema::from(branch_ds.schema());
    assert_eq!(
        branch_stored.field_with_name("amount").unwrap().data_type(),
        &DataType::Decimal32(9, 2)
    );
    assert_eq!(
        branch_stored.field_with_name("nested").unwrap().data_type(),
        &nested_target_type
    );
    let branch_batches: Vec<RecordBatch> = branch_ds
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        collect_rows(&branch_batches),
        vec![
            (1, Some(125), Some(Some(1000))),
            (2, Some(-250), Some(Some(2000))),
            (3, None, None),
            (4, Some(50), Some(None)),
            (5, Some(350), Some(Some(3000))),
        ]
    );

    // Scale mismatch is not silently rounded and fails as TableSchemaValidationError.
    let bad_scale_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("amount", DataType::Decimal128(38, 3), true),
        Field::new(
            "nested",
            DataType::Struct(vec![Field::new("d", DataType::Decimal128(38, 2), true)].into()),
            true,
        ),
    ]));
    let bad_scale_nested = StructArray::from(vec![(
        Arc::new(Field::new("d", DataType::Decimal128(38, 2), true)),
        Arc::new(
            Decimal128Array::from(vec![Some(100)])
                .with_precision_and_scale(38, 2)
                .unwrap(),
        ) as ArrayRef,
    )]);
    let bad_scale_batch = RecordBatch::try_new(
        bad_scale_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![6])),
            Arc::new(
                Decimal128Array::from(vec![Some(1234)])
                    .with_precision_and_scale(38, 3)
                    .unwrap(),
            ),
            Arc::new(bad_scale_nested),
        ],
    )
    .unwrap();
    let scale_err = namespace
        .insert_into_table(
            InsertIntoTableRequest {
                id: Some(table_id.clone()),
                mode: Some("append".to_string()),
                ..Default::default()
            },
            bytes::Bytes::from(create_ipc_data_from_batches(
                bad_scale_schema,
                vec![bad_scale_batch],
            )),
        )
        .await
        .unwrap_err();
    match &scale_err {
        lance_core::Error::Namespace { source, .. } => {
            let ns_err = source.downcast_ref::<NamespaceError>().unwrap();
            assert_eq!(
                ns_err.code(),
                ErrorCode::TableSchemaValidationError,
                "{ns_err}"
            );
        }
        other => panic!("expected TableSchemaValidationError, got {other:?}"),
    }
    let ds = Dataset::open(&location).await.unwrap();
    assert_eq!(ds.version().version, 2);

    // Multi-batch overflow (batch 1 valid, batch 2 overflows) fails atomically with
    // NamespaceError::InvalidInput and leaves the table at v2 with no partial rows.
    let err = namespace
        .insert_into_table(
            InsertIntoTableRequest {
                id: Some(table_id.clone()),
                mode: Some("append".to_string()),
                ..Default::default()
            },
            make_decimal128_ipc(vec![
                make_decimal128_batch(vec![(7, Some(100), Some(Some(1000)))]),
                make_decimal128_batch(vec![(8, Some(1_000_000_000), Some(Some(4000)))]),
            ]),
        )
        .await
        .unwrap_err();
    match &err {
        lance_core::Error::Namespace { source, .. } => {
            let ns_err = source.downcast_ref::<NamespaceError>().unwrap();
            assert_eq!(ns_err.code(), ErrorCode::InvalidInput, "{ns_err}");
            assert!(ns_err.message().contains("Column 'amount'"), "{ns_err}");
            assert!(ns_err.message().contains("Decimal32(9, 2)"), "{ns_err}");
        }
        other => panic!("expected NamespaceError::InvalidInput, got {other:?}"),
    }
    let ds = Dataset::open(&location).await.unwrap();
    assert_eq!(ds.version().version, 2);
    assert_eq!(ds.count_rows(None).await.unwrap(), 4);

    // Keys-only merge on a non-decimal key (`id`) skips narrowing unused narrow-decimal
    // payload columns even when the source carries an out-of-range value.
    let key_delete_resp = namespace
        .merge_insert_into_table(
            MergeInsertIntoTableRequest {
                id: Some(table_id.clone()),
                on: Some(vec!["id".to_string()]),
                when_matched_update_all: None,
                when_not_matched_insert_all: Some(false),
                when_not_matched_by_source_delete: Some(true),
                ..Default::default()
            },
            make_decimal128_ipc(vec![make_decimal128_batch(vec![
                (1, Some(1_000_000_000), Some(Some(9999))),
                (2, Some(1_000_000_000), Some(Some(9999))),
            ])]),
        )
        .await
        .unwrap();
    assert_eq!(key_delete_resp.num_deleted_rows, Some(2));
    assert_eq!(key_delete_resp.version, Some(3));
    let ds = Dataset::open(&location).await.unwrap();
    let remaining: Vec<RecordBatch> = ds
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        collect_rows(&remaining),
        vec![
            (1, Some(125), Some(Some(1000))),
            (2, Some(-250), Some(Some(2000))),
        ]
    );

    // Overwrite mode replaces the schema rather than narrowing into the old column types.
    namespace
        .insert_into_table(
            InsertIntoTableRequest {
                id: Some(table_id.clone()),
                mode: Some("overwrite".to_string()),
                ..Default::default()
            },
            make_decimal128_ipc(vec![make_decimal128_batch(vec![(
                10,
                Some(1_000_000_000),
                Some(Some(5000)),
            )])]),
        )
        .await
        .unwrap();
    let ds = Dataset::open(&location).await.unwrap();
    let stored = arrow::datatypes::Schema::from(ds.schema());
    assert_eq!(
        stored.field_with_name("amount").unwrap().data_type(),
        &DataType::Decimal128(38, 2)
    );
}

#[tokio::test]
async fn test_writes_into_declared_empty_table_do_not_narrow() {
    use arrow::array::Decimal128Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use lance_namespace::models::{
        DeclareTableRequest, InsertIntoTableRequest, MergeInsertIntoTableRequest,
    };

    let (namespace, _temp_dir) = create_test_namespace().await;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "d",
        DataType::Decimal128(18, 2),
        true,
    )]));
    let make_ipc = |val: i128| {
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(
                Decimal128Array::from(vec![Some(val)])
                    .with_precision_and_scale(18, 2)
                    .unwrap(),
            )],
        )
        .unwrap();
        bytes::Bytes::from(create_ipc_data_from_batches(schema.clone(), vec![batch]))
    };

    // 1. insert_into_table on a declared-empty table keeps Decimal128.
    let insert_id = vec!["declared_decimal128_insert".to_string()];
    let insert_loc = namespace
        .declare_table(DeclareTableRequest {
            id: Some(insert_id.clone()),
            ..Default::default()
        })
        .await
        .unwrap()
        .location
        .unwrap();
    namespace
        .insert_into_table(
            InsertIntoTableRequest {
                id: Some(insert_id),
                mode: None,
                ..Default::default()
            },
            make_ipc(100),
        )
        .await
        .unwrap();
    let ds = Dataset::open(&insert_loc).await.unwrap();
    assert_eq!(
        arrow::datatypes::Schema::from(ds.schema())
            .field_with_name("d")
            .unwrap()
            .data_type(),
        &DataType::Decimal128(18, 2)
    );

    // 2. merge_insert_into_table on a declared-empty table also takes WriteMode::Create
    //    and keeps Decimal128 without attempting to open a non-existent dataset.
    let merge_id = vec!["declared_decimal128_merge".to_string()];
    let merge_loc = namespace
        .declare_table(DeclareTableRequest {
            id: Some(merge_id.clone()),
            ..Default::default()
        })
        .await
        .unwrap()
        .location
        .unwrap();
    let merge_resp = namespace
        .merge_insert_into_table(
            MergeInsertIntoTableRequest {
                id: Some(merge_id),
                on: Some(vec!["d".to_string()]),
                when_matched_update_all: Some(true),
                when_not_matched_insert_all: Some(true),
                ..Default::default()
            },
            make_ipc(200),
        )
        .await
        .unwrap();
    assert_eq!(merge_resp.num_inserted_rows, Some(1));
    let ds = Dataset::open(&merge_loc).await.unwrap();
    assert_eq!(
        arrow::datatypes::Schema::from(ds.schema())
            .field_with_name("d")
            .unwrap()
            .data_type(),
        &DataType::Decimal128(18, 2)
    );
}

#[tokio::test]
async fn test_merge_insert_into_table_narrows_decimal128_including_join_key() {
    use arrow::array::{
        Array, ArrayRef, Decimal32Array, Decimal64Array, Decimal128Array, StructArray,
        cast::AsArray,
        types::{Decimal32Type, Decimal64Type},
    };
    use arrow::buffer::NullBuffer;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use futures::TryStreamExt;
    use lance::dataset::WriteParams;
    use lance_namespace::error::{ErrorCode, NamespaceError};
    use lance_namespace::models::{DeclareTableRequest, MergeInsertIntoTableRequest};

    let (namespace, _temp_dir) = create_test_namespace().await;
    let table_id = vec!["decimal_merge_insert".to_string()];
    let declared = namespace
        .declare_table(DeclareTableRequest {
            id: Some(table_id.clone()),
            ..Default::default()
        })
        .await
        .unwrap();
    let location = declared.location.unwrap();

    let struct_target =
        DataType::Struct(vec![Field::new("amount", DataType::Decimal32(9, 2), true)].into());
    let target_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Decimal32(9, 2), false),
        Field::new("v", DataType::Decimal64(18, 2), true),
        Field::new("s", struct_target.clone(), true),
    ]));
    let seed_struct = StructArray::from(vec![(
        Arc::new(Field::new("amount", DataType::Decimal32(9, 2), true)),
        Arc::new(
            Decimal32Array::from(vec![Some(100), Some(200)])
                .with_precision_and_scale(9, 2)
                .unwrap(),
        ) as ArrayRef,
    )]);
    let seed = RecordBatch::try_new(
        target_schema.clone(),
        vec![
            Arc::new(
                Decimal32Array::from(vec![100, 200])
                    .with_precision_and_scale(9, 2)
                    .unwrap(),
            ),
            Arc::new(
                Decimal64Array::from(vec![Some(1000), Some(2000)])
                    .with_precision_and_scale(18, 2)
                    .unwrap(),
            ),
            Arc::new(seed_struct),
        ],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(seed)], target_schema),
        &location,
        Some(WriteParams {
            data_storage_version: Some("2.3".parse().unwrap()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let make_src_batch = |rows: Vec<(i128, Option<i128>, Option<Option<i128>>)>| -> RecordBatch {
        let s_type =
            DataType::Struct(vec![Field::new("amount", DataType::Decimal128(38, 2), true)].into());
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Decimal128(38, 2), false),
            Field::new("v", DataType::Decimal128(38, 2), true),
            Field::new("s", s_type, true),
        ]));
        let keys: Vec<i128> = rows.iter().map(|(k, _, _)| *k).collect();
        let vals: Vec<Option<i128>> = rows.iter().map(|(_, v, _)| *v).collect();
        let s_valid: Vec<bool> = rows.iter().map(|(_, _, s)| s.is_some()).collect();
        let amounts: Vec<Option<i128>> = rows.iter().map(|(_, _, s)| s.flatten()).collect();
        let s = StructArray::new(
            vec![Arc::new(Field::new(
                "amount",
                DataType::Decimal128(38, 2),
                true,
            ))]
            .into(),
            vec![Arc::new(
                Decimal128Array::from(amounts)
                    .with_precision_and_scale(38, 2)
                    .unwrap(),
            ) as ArrayRef],
            Some(NullBuffer::from(s_valid)),
        );
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(
                    Decimal128Array::from(keys)
                        .with_precision_and_scale(38, 2)
                        .unwrap(),
                ),
                Arc::new(
                    Decimal128Array::from(vals)
                        .with_precision_and_scale(38, 2)
                        .unwrap(),
                ),
                Arc::new(s),
            ],
        )
        .unwrap()
    };
    let make_src = |batches: Vec<RecordBatch>| -> bytes::Bytes {
        let schema = batches[0].schema();
        bytes::Bytes::from(create_ipc_data_from_batches(schema, batches))
    };

    // Match on Decimal32 key `k`: update k=1.00 and insert k=3.00 and k=4.00 (with NULLs)
    // across multiple IPC batches.
    let resp = namespace
        .merge_insert_into_table(
            MergeInsertIntoTableRequest {
                id: Some(table_id.clone()),
                on: Some(vec!["k".to_string()]),
                when_matched_update_all: Some(true),
                when_not_matched_insert_all: Some(true),
                ..Default::default()
            },
            make_src(vec![
                make_src_batch(vec![(100, Some(1500), Some(Some(150)))]),
                make_src_batch(vec![(300, Some(3000), Some(Some(350))), (400, None, None)]),
            ]),
        )
        .await
        .unwrap();
    assert_eq!(resp.num_updated_rows, Some(1));
    assert_eq!(resp.num_inserted_rows, Some(2));
    assert_eq!(resp.version, Some(2));

    let ds = Dataset::open(&location).await.unwrap();
    let stored = arrow::datatypes::Schema::from(ds.schema());
    assert_eq!(
        stored.field_with_name("k").unwrap().data_type(),
        &DataType::Decimal32(9, 2)
    );
    assert_eq!(
        stored.field_with_name("v").unwrap().data_type(),
        &DataType::Decimal64(18, 2)
    );
    assert_eq!(
        stored.field_with_name("s").unwrap().data_type(),
        &struct_target
    );
    let batches: Vec<RecordBatch> = ds
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut rows: Vec<(i32, Option<i64>, Option<Option<i32>>)> = Vec::new();
    for batch in &batches {
        let ks = batch["k"].as_primitive::<Decimal32Type>();
        let vs = batch["v"].as_primitive::<Decimal64Type>();
        let s_struct = batch["s"].as_struct();
        let ss = s_struct
            .column_by_name("amount")
            .unwrap()
            .as_primitive::<Decimal32Type>();
        for i in 0..batch.num_rows() {
            let v = vs.is_valid(i).then(|| vs.value(i));
            let s = s_struct
                .is_valid(i)
                .then(|| ss.is_valid(i).then(|| ss.value(i)));
            rows.push((ks.value(i), v, s));
        }
    }
    rows.sort_unstable();
    assert_eq!(
        rows,
        vec![
            (100, Some(1500), Some(Some(150))),
            (200, Some(2000), Some(Some(200))),
            (300, Some(3000), Some(Some(350))),
            (400, None, None),
        ]
    );

    // Multi-batch nested overflow (batch 1 valid, batch 2 overflows) fails atomically with
    // NamespaceError::InvalidInput and leaves the table at v2.
    let err = namespace
        .merge_insert_into_table(
            MergeInsertIntoTableRequest {
                id: Some(table_id.clone()),
                on: Some(vec!["k".to_string()]),
                when_matched_update_all: Some(true),
                when_not_matched_insert_all: Some(true),
                ..Default::default()
            },
            make_src(vec![
                make_src_batch(vec![(500, Some(5000), Some(Some(500)))]),
                make_src_batch(vec![(100, Some(999), Some(Some(1_000_000_000)))]),
            ]),
        )
        .await
        .unwrap_err();
    match &err {
        lance_core::Error::Namespace { source, .. } => {
            let ns_err = source.downcast_ref::<NamespaceError>().unwrap();
            assert_eq!(ns_err.code(), ErrorCode::InvalidInput, "{ns_err}");
            assert!(ns_err.message().contains("Column 's.amount'"), "{ns_err}");
            assert!(ns_err.message().contains("Decimal32(9, 2)"), "{ns_err}");
        }
        other => panic!("expected NamespaceError::InvalidInput, got {other:?}"),
    }
    let ds = Dataset::open(&location).await.unwrap();
    assert_eq!(ds.version().version, 2);
    assert_eq!(ds.count_rows(None).await.unwrap(), 4);

    // Keys-only merge (no update, no insert, only filtered/unfiltered delete-by-source)
    // narrows only the resolved join key (case-insensitive / backtick-quoted) and ignores
    // out-of-range values in unused payload columns.
    let filt_delete_resp = namespace
        .merge_insert_into_table(
            MergeInsertIntoTableRequest {
                id: Some(table_id.clone()),
                on: Some(vec!["K".to_string()]),
                when_matched_update_all: None,
                when_not_matched_insert_all: Some(false),
                when_not_matched_by_source_delete_filt: Some("k >= 4.00".to_string()),
                ..Default::default()
            },
            make_src(vec![make_src_batch(vec![
                (100, Some(999), Some(Some(1_000_000_000))),
                (200, Some(999), Some(Some(1_000_000_000))),
            ])]),
        )
        .await
        .unwrap();
    assert_eq!(filt_delete_resp.num_updated_rows, Some(0));
    assert_eq!(filt_delete_resp.num_inserted_rows, Some(0));
    assert_eq!(filt_delete_resp.num_deleted_rows, Some(1));
    assert_eq!(filt_delete_resp.version, Some(3));

    // Overflow in the join key itself is still rejected in keys-only mode, even with
    // case-insensitive `on`.
    let key_overflow = namespace
        .merge_insert_into_table(
            MergeInsertIntoTableRequest {
                id: Some(table_id.clone()),
                on: Some(vec!["K".to_string()]),
                when_matched_update_all: None,
                when_not_matched_insert_all: Some(false),
                when_not_matched_by_source_delete: Some(true),
                ..Default::default()
            },
            make_src(vec![make_src_batch(vec![(
                1_000_000_000,
                Some(999),
                Some(Some(1_000_000_000)),
            )])]),
        )
        .await
        .unwrap_err();
    match &key_overflow {
        lance_core::Error::Namespace { source, .. } => {
            let ns_err = source.downcast_ref::<NamespaceError>().unwrap();
            assert_eq!(ns_err.code(), ErrorCode::InvalidInput, "{ns_err}");
            assert!(ns_err.message().contains("Column 'k'"), "{ns_err}");
            assert!(ns_err.message().contains("Decimal32(9, 2)"), "{ns_err}");
        }
        other => panic!("expected NamespaceError::InvalidInput, got {other:?}"),
    }
    let ds = Dataset::open(&location).await.unwrap();
    assert_eq!(ds.version().version, 3);

    // Backtick-quoted `on` also resolves the join key and deletes unmatched k=3.00,
    // leaving k=1.00 and k=2.00 untouched.
    let delete_resp = namespace
        .merge_insert_into_table(
            MergeInsertIntoTableRequest {
                id: Some(table_id),
                on: Some(vec!["`k`".to_string()]),
                when_matched_update_all: None,
                when_not_matched_insert_all: Some(false),
                when_not_matched_by_source_delete: Some(true),
                ..Default::default()
            },
            make_src(vec![make_src_batch(vec![
                (100, Some(999), Some(Some(1_000_000_000))),
                (200, Some(999), Some(Some(1_000_000_000))),
            ])]),
        )
        .await
        .unwrap();
    assert_eq!(delete_resp.num_updated_rows, Some(0));
    assert_eq!(delete_resp.num_inserted_rows, Some(0));
    assert_eq!(delete_resp.num_deleted_rows, Some(1));
    assert_eq!(delete_resp.version, Some(4));

    let ds = Dataset::open(&location).await.unwrap();
    let remaining_batches: Vec<RecordBatch> = ds
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut remaining_rows: Vec<(i32, Option<i64>, Option<Option<i32>>)> = Vec::new();
    for batch in &remaining_batches {
        let ks = batch["k"].as_primitive::<Decimal32Type>();
        let vs = batch["v"].as_primitive::<Decimal64Type>();
        let s_struct = batch["s"].as_struct();
        let ss = s_struct
            .column_by_name("amount")
            .unwrap()
            .as_primitive::<Decimal32Type>();
        for i in 0..batch.num_rows() {
            let v = vs.is_valid(i).then(|| vs.value(i));
            let s = s_struct
                .is_valid(i)
                .then(|| ss.is_valid(i).then(|| ss.value(i)));
            remaining_rows.push((ks.value(i), v, s));
        }
    }
    remaining_rows.sort_unstable();
    assert_eq!(
        remaining_rows,
        vec![
            (100, Some(1500), Some(Some(150))),
            (200, Some(2000), Some(Some(200))),
        ]
    );
}
