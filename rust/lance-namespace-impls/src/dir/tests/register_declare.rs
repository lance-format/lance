// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use lance::dataset::ColumnAlteration;
use lance_namespace::models::RegisterTableRequest;

#[tokio::test]
async fn test_describe_table_registered_snapshot() {
    let temp = TempStdDir::default();
    let root = temp.to_str().unwrap();
    let listing = DirectoryNamespaceBuilder::new(root)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();
    create_scalar_table(&listing, "source").await;
    let mut main = open_dataset(&listing, "source").await;
    let mut dev = main.create_branch("dev", 1, None).await.unwrap();
    dev.tags().create("release", 1).await.unwrap();
    main.tags().create("main-tag", 1).await.unwrap();
    dev.alter_columns(&[ColumnAlteration::new("id".into()).rename("new_id".into())])
        .await
        .unwrap();

    let catalog = DirectoryNamespaceBuilder::new(root)
        .dir_listing_enabled(false)
        .table_version_tracking_enabled(true)
        .storage_options(HashMap::from([("application".into(), "reader".into())]))
        .build()
        .await
        .unwrap();
    let branch_path = uri_to_url(dev.uri()).unwrap().to_file_path().unwrap();
    let id = Some(vec!["registered".into()]);
    catalog
        .register_table(RegisterTableRequest {
            id: id.clone(),
            ..RegisterTableRequest::new("source.lance/tree/dev".into())
        })
        .await
        .unwrap();
    let selected = DescribeTableRequest {
        id,
        tag: Some("release".into()),
        load_detailed_metadata: Some(true),
        ..Default::default()
    };
    let response = catalog.describe_table(selected.clone()).await.unwrap();
    assert_eq!(
        (
            response.schema.unwrap().fields[0].name.as_str(),
            response.version
        ),
        ("id", Some(1)),
        "selected schema differs from the direct dataset snapshot"
    );
    assert_eq!(response.managed_versioning, Some(true));
    assert!(response.storage_options.is_none());
    assert_eq!(response.table_uri, response.location);
    assert_eq!(
        uri_to_url(&response.location.unwrap())
            .unwrap()
            .to_file_path()
            .unwrap(),
        branch_path
    );
    let manifest = catalog.manifest_ns_for_read().unwrap();
    let direct = manifest.describe_table(selected.clone()).await.unwrap();
    assert_eq!(direct.schema.unwrap().fields[0].name, "id");
    assert_eq!(direct.storage_options.unwrap()["application"], "reader");
    let private = manifest
        .describe_table(DescribeTableRequest {
            vend_credentials: Some(false),
            ..selected.clone()
        })
        .await
        .unwrap();
    assert!(private.storage_options.is_none());
    let error = catalog
        .describe_table(DescribeTableRequest {
            tag: Some("main-tag".into()),
            ..selected.clone()
        })
        .await
        .unwrap_err();
    assert_eq!(mutation_error_code(error), ErrorCode::Unsupported);

    append_unreadable_manifest(&catalog, &dev).await;
    // A direct registration needs a readable local manifest to locate the owner of a tag.
    let error = catalog.describe_table(selected.clone()).await.unwrap_err();
    assert_eq!(mutation_error_code(error), ErrorCode::Unsupported);
    let pinned = catalog
        .describe_table(DescribeTableRequest {
            tag: None,
            branch: Some("dev".into()),
            version: Some(1),
            ..selected
        })
        .await
        .unwrap();
    assert_eq!(pinned.schema.unwrap().fields[0].name, "id");
    assert_eq!(pinned.version, Some(1));
}

#[tokio::test]
async fn test_register_table() {
    use lance_namespace::models::{RegisterTableRequest, TableExistsRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .dir_listing_to_manifest_migration_enabled(true)
        .build()
        .await
        .unwrap();

    // Create a physical table first using lance directly
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);

    let table_uri = format!("{}/external_table.lance", temp_path);
    let cursor = Cursor::new(ipc_data);
    let stream_reader = StreamReader::try_new(cursor, None).unwrap();
    let batches: Vec<_> = stream_reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    let schema = batches[0].schema();
    let batch_results: Vec<_> = batches.into_iter().map(Ok).collect();
    let reader = RecordBatchIterator::new(batch_results, schema);
    Dataset::write(Box::new(reader), &table_uri, None)
        .await
        .unwrap();

    // Register the table
    let mut register_req = RegisterTableRequest::new("external_table.lance".to_string());
    register_req.id = Some(vec!["registered_table".to_string()]);

    let response = namespace.register_table(register_req).await.unwrap();
    assert_eq!(response.location, Some("external_table.lance".to_string()));

    // Verify table exists in namespace
    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["registered_table".to_string()]);
    assert!(namespace.table_exists(exists_req).await.is_ok());

    // Verify we can list the table
    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    let tables = namespace.list_tables(list_req).await.unwrap();
    assert!(tables.tables.contains(&"registered_table".to_string()));
}

/// The URL parser drops tabs and line breaks, so a location made of them would
/// name its parent directory, which a drop then deletes.
#[rstest]
#[case::newline_segment("data/\n")]
#[case::tab_segment("data/\t")]
#[case::carriage_return("data/t\r.lance")]
#[tokio::test]
async fn test_register_table_rejects_control_characters(#[case] location: &str) {
    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .build()
        .await
        .unwrap();

    let mut register_req = RegisterTableRequest::new(location.to_string());
    register_req.id = Some(vec!["t".to_string()]);
    let err = namespace.register_table(register_req).await.unwrap_err();
    assert!(
        err.to_string()
            .contains("must not contain control characters"),
        "{err}"
    );
}

#[tokio::test]
async fn test_register_table_duplicate_fails() {
    use lance_namespace::models::RegisterTableRequest;

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .build()
        .await
        .unwrap();

    // Register a table
    let mut register_req = RegisterTableRequest::new("test_table.lance".to_string());
    register_req.id = Some(vec!["test_table".to_string()]);

    namespace
        .register_table(register_req.clone())
        .await
        .unwrap();

    // Try to register again - should fail
    let result = namespace.register_table(register_req).await;
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("already exists"));
}

#[tokio::test]
async fn test_deregister_table() {
    use lance_namespace::models::{DeregisterTableRequest, TableExistsRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    // Create namespace with manifest-only mode (no directory listing fallback)
    // This ensures deregistered tables are truly invisible
    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(true)
        .dir_listing_enabled(false)
        .build()
        .await
        .unwrap();

    // Create a table
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    namespace
        .create_table(create_req, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Verify table exists
    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["test_table".to_string()]);
    assert!(namespace.table_exists(exists_req.clone()).await.is_ok());

    // Deregister the table
    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["test_table".to_string()]);
    let response = namespace.deregister_table(deregister_req).await.unwrap();

    // Should return location and id
    assert!(
        response.location.is_some(),
        "Deregister should return location"
    );
    let location = response.location.as_ref().unwrap();
    // Location should be a proper file:// URI with the temp path
    // Use uri_to_url to normalize the temp path to a URL for comparison
    let expected_url =
        lance_io::storage::uri_to_url(temp_path).expect("Failed to convert temp path to URL");
    let expected_prefix = expected_url.to_string();
    assert!(
        location.starts_with(&expected_prefix),
        "Location should start with '{}', got: {}",
        expected_prefix,
        location
    );
    assert!(
        location.contains("test_table"),
        "Location should contain table name: {}",
        location
    );
    assert_eq!(response.id, Some(vec!["test_table".to_string()]));

    // Verify table no longer exists in namespace (removed from manifest)
    assert!(namespace.table_exists(exists_req).await.is_err());

    // Verify physical data still exists at the returned location
    let dataset = Dataset::open(location).await;
    assert!(
        dataset.is_ok(),
        "Physical table data should still exist at {}",
        location
    );
}

#[tokio::test]
async fn test_deregister_table_in_child_namespace() {
    use lance_namespace::models::{
        CreateNamespaceRequest, DeregisterTableRequest, TableExistsRequest,
    };

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .build()
        .await
        .unwrap();

    // Create child namespace
    let mut create_ns_req = CreateNamespaceRequest::new();
    create_ns_req.id = Some(vec!["test_ns".to_string()]);
    namespace.create_namespace(create_ns_req).await.unwrap();

    // Create a table in the child namespace
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_ns".to_string(), "test_table".to_string()]);
    namespace
        .create_table(create_req, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Deregister the table
    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["test_ns".to_string(), "test_table".to_string()]);
    let response = namespace.deregister_table(deregister_req).await.unwrap();

    // Should return location and id in child namespace
    assert!(
        response.location.is_some(),
        "Deregister should return location"
    );
    let location = response.location.as_ref().unwrap();
    // Location should be a proper file:// URI with the temp path
    // Use uri_to_url to normalize the temp path to a URL for comparison
    let expected_url =
        lance_io::storage::uri_to_url(temp_path).expect("Failed to convert temp path to URL");
    let expected_prefix = expected_url.to_string();
    assert!(
        location.starts_with(&expected_prefix),
        "Location should start with '{}', got: {}",
        expected_prefix,
        location
    );
    assert!(
        location.contains("test_ns") && location.contains("test_table"),
        "Location should contain namespace and table name: {}",
        location
    );
    assert_eq!(
        response.id,
        Some(vec!["test_ns".to_string(), "test_table".to_string()])
    );

    // Verify table no longer exists
    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["test_ns".to_string(), "test_table".to_string()]);
    assert!(namespace.table_exists(exists_req).await.is_err());
}

#[tokio::test]
async fn test_register_without_manifest_fails() {
    use lance_namespace::models::RegisterTableRequest;

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    // Create namespace without manifest
    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();

    // Try to register - should fail (register requires manifest)
    let mut register_req = RegisterTableRequest::new("test_table.lance".to_string());
    register_req.id = Some(vec!["test_table".to_string()]);
    let result = namespace.register_table(register_req).await;
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("manifest mode is enabled")
    );

    // Note: deregister_table now works in V1 mode via .lance-deregistered marker files
    // See test_deregister_table_v1_mode for that test case
}

#[tokio::test]
async fn test_register_table_rejects_absolute_uri() {
    use lance_namespace::models::RegisterTableRequest;

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .build()
        .await
        .unwrap();

    // Try to register with absolute URI - should fail
    let mut register_req = RegisterTableRequest::new("s3://bucket/table.lance".to_string());
    register_req.id = Some(vec!["test_table".to_string()]);
    let result = namespace.register_table(register_req).await;
    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string();
    assert!(err_msg.contains("Absolute URIs are not allowed"));
}

#[tokio::test]
async fn test_register_table_rejects_absolute_path() {
    use lance_namespace::models::RegisterTableRequest;

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .build()
        .await
        .unwrap();

    // Try to register with absolute path - should fail
    let mut register_req = RegisterTableRequest::new("/tmp/table.lance".to_string());
    register_req.id = Some(vec!["test_table".to_string()]);
    let result = namespace.register_table(register_req).await;
    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string();
    assert!(err_msg.contains("Absolute paths are not allowed"));
}

#[tokio::test]
async fn test_register_table_rejects_path_traversal() {
    use lance_namespace::models::RegisterTableRequest;

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .build()
        .await
        .unwrap();

    // Try to register with path traversal - should fail
    let mut register_req = RegisterTableRequest::new("../outside/table.lance".to_string());
    register_req.id = Some(vec!["test_table".to_string()]);
    let result = namespace.register_table(register_req).await;
    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string();
    assert!(err_msg.contains("Path traversal is not allowed"));
}

#[tokio::test]
async fn test_namespace_write() {
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use arrow::record_batch::{RecordBatch, RecordBatchIterator};
    use lance::dataset::{Dataset, WriteMode, WriteParams};
    use lance_namespace::LanceNamespace;
    use lance_namespace::models::CreateNamespaceRequest;

    let (namespace, _temp_dir) = create_test_namespace().await;
    let namespace = Arc::new(namespace) as Arc<dyn LanceNamespace>;

    // Use child namespace instead of root
    let table_id = vec!["test_ns".to_string(), "test_table".to_string()];

    // Writing into a namespace that does not exist is rejected, so create it first.
    let mut create_ns_req = CreateNamespaceRequest::new();
    create_ns_req.id = Some(vec!["test_ns".to_string()]);
    namespace.create_namespace(create_ns_req).await.unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, false),
        ArrowField::new("b", DataType::Int32, false),
    ]));

    // Test 1: CREATE mode
    let data1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(Int32Array::from(vec![10, 20, 30])),
        ],
    )
    .unwrap();

    let reader1 = RecordBatchIterator::new(vec![data1].into_iter().map(Ok), schema.clone());
    let dataset = Dataset::write_into_namespace(reader1, namespace.clone(), table_id.clone(), None)
        .await
        .unwrap();

    assert_eq!(dataset.count_rows(None).await.unwrap(), 3);
    assert_eq!(dataset.version().version, 1);

    // Test 2: APPEND mode
    let data2 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![4, 5])),
            Arc::new(Int32Array::from(vec![40, 50])),
        ],
    )
    .unwrap();

    let params_append = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };

    let reader2 = RecordBatchIterator::new(vec![data2].into_iter().map(Ok), schema.clone());
    let dataset = Dataset::write_into_namespace(
        reader2,
        namespace.clone(),
        table_id.clone(),
        Some(params_append),
    )
    .await
    .unwrap();

    assert_eq!(dataset.count_rows(None).await.unwrap(), 5);
    assert_eq!(dataset.version().version, 2);

    // Test 3: OVERWRITE mode
    let data3 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![100, 200])),
            Arc::new(Int32Array::from(vec![1000, 2000])),
        ],
    )
    .unwrap();

    let params_overwrite = WriteParams {
        mode: WriteMode::Overwrite,
        ..Default::default()
    };

    let reader3 = RecordBatchIterator::new(vec![data3].into_iter().map(Ok), schema.clone());
    let dataset = Dataset::write_into_namespace(
        reader3,
        namespace.clone(),
        table_id.clone(),
        Some(params_overwrite),
    )
    .await
    .unwrap();

    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
    assert_eq!(dataset.version().version, 3);

    // Verify old data was replaced
    let result = dataset.scan().try_into_batch().await.unwrap();
    let a_col = result
        .column_by_name("a")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(a_col.values(), &[100, 200]);
}

// ============================================================
// Tests for declare_table
// ============================================================

#[tokio::test]
async fn test_declare_table_v1_mode() {
    use lance_namespace::models::{
        DeclareTableRequest, DescribeTableRequest, ListTablesRequest, TableExistsRequest,
    };

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    // Create namespace in V1 mode (no manifest)
    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();

    // Declare a table
    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    let response = namespace.declare_table(declare_req).await.unwrap();

    // Should return location
    assert!(response.location.is_some());
    let location = response.location.as_ref().unwrap();
    assert!(location.ends_with("test_table.lance"));

    // Table should exist (via reserved file)
    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["test_table".to_string()]);
    assert!(namespace.table_exists(exists_req).await.is_ok());

    // Describe should work but return no version/schema (not written yet)
    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    let describe_response = namespace.describe_table(describe_req).await.unwrap();
    assert!(describe_response.location.is_some());
    assert!(describe_response.version.is_none()); // Not written yet
    assert!(describe_response.schema.is_none()); // Not written yet
    assert_eq!(describe_response.is_only_declared, None);

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    describe_req.check_declared = Some(true);
    let describe_response = namespace.describe_table(describe_req).await.unwrap();
    assert_eq!(describe_response.is_only_declared, Some(true));

    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    let list_response = namespace.list_tables(list_req.clone()).await.unwrap();
    assert_eq!(list_response.tables, vec!["test_table".to_string()]);

    list_req.include_declared = Some(false);
    let list_response = namespace.list_tables(list_req).await.unwrap();
    assert!(list_response.tables.is_empty());
}

#[tokio::test]
async fn test_insert_into_declared_table_promotes_it_from_declared_state() {
    use lance_namespace::models::{
        DeclareTableRequest, DescribeTableRequest, InsertIntoTableRequest,
    };

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    namespace.declare_table(declare_req).await.unwrap();

    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut insert_req = InsertIntoTableRequest::new();
    insert_req.id = Some(vec!["test_table".to_string()]);
    let response = namespace
        .insert_into_table(insert_req, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();
    assert_eq!(response.num_inserted_rows, Some(0));
    assert_eq!(response.version, Some(1));

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    describe_req.load_detailed_metadata = Some(true);
    let describe_response = namespace.describe_table(describe_req).await.unwrap();

    assert_eq!(describe_response.is_only_declared, Some(false));
    assert_eq!(describe_response.version, Some(1));
    assert!(describe_response.schema.is_some());

    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    list_req.include_declared = Some(false);
    assert_eq!(
        namespace.list_tables(list_req).await.unwrap().tables,
        vec!["test_table".to_string()]
    );
}

#[tokio::test]
async fn test_create_table_after_declare_table_v1_mode_creates_table() {
    use lance_namespace::models::{DeclareTableRequest, DescribeTableRequest, ListTablesRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    namespace.declare_table(declare_req).await.unwrap();

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    let response = namespace
        .create_table(
            create_req,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();

    assert_eq!(response.version, Some(1));

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    describe_req.load_detailed_metadata = Some(true);
    let describe_response = namespace.describe_table(describe_req).await.unwrap();
    assert_eq!(describe_response.is_only_declared, Some(false));
    assert_eq!(describe_response.version, Some(1));

    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    list_req.include_declared = Some(false);
    assert_eq!(
        namespace.list_tables(list_req).await.unwrap().tables,
        vec!["test_table".to_string()]
    );
}

#[tokio::test]
async fn test_insert_into_declared_table_with_manifest_promotes_it() {
    use lance_namespace::models::{
        DeclareTableRequest, DescribeTableRequest, InsertIntoTableRequest, ListTablesRequest,
    };

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(true)
        .dir_listing_enabled(false)
        .build()
        .await
        .unwrap();

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    namespace.declare_table(declare_req).await.unwrap();

    let mut insert_req = InsertIntoTableRequest::new();
    insert_req.id = Some(vec!["test_table".to_string()]);
    let response = namespace
        .insert_into_table(
            insert_req,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();
    assert_eq!(response.num_inserted_rows, Some(2));
    assert_eq!(response.version, Some(1));

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    describe_req.load_detailed_metadata = Some(true);
    let describe_response = namespace.describe_table(describe_req).await.unwrap();
    assert_eq!(describe_response.is_only_declared, Some(false));
    assert_eq!(describe_response.version, Some(1));

    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    list_req.include_declared = Some(false);
    assert_eq!(
        namespace.list_tables(list_req).await.unwrap().tables,
        vec!["test_table".to_string()]
    );
}

#[tokio::test]
async fn test_create_table_after_declare_table_with_manifest_creates_table() {
    use lance_namespace::models::{
        CreateTableRequest, DeclareTableRequest, DescribeTableRequest, ListTablesRequest,
    };

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(true)
        .dir_listing_enabled(false)
        .build()
        .await
        .unwrap();

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    declare_req.properties = Some(HashMap::from([("owner".to_string(), "alice".to_string())]));
    namespace.declare_table(declare_req).await.unwrap();

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    create_req.mode = Some("Overwrite".to_string());
    let response = namespace
        .create_table(
            create_req,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();

    assert_eq!(response.version, Some(1));
    assert_eq!(
        response
            .properties
            .as_ref()
            .and_then(|properties| properties.get("owner")),
        Some(&"alice".to_string())
    );

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    describe_req.load_detailed_metadata = Some(true);
    let describe_response = namespace.describe_table(describe_req).await.unwrap();
    assert_eq!(describe_response.is_only_declared, Some(false));
    assert_eq!(describe_response.version, Some(1));
    assert_eq!(
        describe_response
            .properties
            .as_ref()
            .and_then(|properties| properties.get("owner")),
        Some(&"alice".to_string())
    );

    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    list_req.include_declared = Some(false);
    assert_eq!(
        namespace.list_tables(list_req).await.unwrap().tables,
        vec!["test_table".to_string()]
    );
}

#[tokio::test]
async fn test_create_table_after_declare_table_with_manifest_rejects_new_properties() {
    use lance_namespace::models::{CreateTableRequest, DeclareTableRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(true)
        .dir_listing_enabled(false)
        .build()
        .await
        .unwrap();

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    declare_req.properties = Some(HashMap::from([("owner".to_string(), "alice".to_string())]));
    namespace.declare_table(declare_req).await.unwrap();

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    create_req.properties = Some(HashMap::from([("owner".to_string(), "bob".to_string())]));

    let result = namespace
        .create_table(
            create_req,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await;

    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("cannot set properties for already declared table")
    );
}

#[tokio::test]
async fn test_create_table_with_manifest_exist_ok_keeps_existing_table() {
    use lance_namespace::models::{CreateTableRequest, DescribeTableRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(true)
        .dir_listing_enabled(false)
        .build()
        .await
        .unwrap();

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    create_req.properties = Some(HashMap::from([("owner".to_string(), "alice".to_string())]));
    namespace
        .create_table(
            create_req,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    create_req.mode = Some("ExistOk".to_string());
    create_req.properties = Some(HashMap::from([("owner".to_string(), "bob".to_string())]));
    let response = namespace
        .create_table(
            create_req,
            bytes::Bytes::from(create_single_row_test_ipc_data()),
        )
        .await
        .unwrap();

    assert_eq!(
        response
            .properties
            .as_ref()
            .and_then(|properties| properties.get("owner")),
        Some(&"alice".to_string())
    );
    assert_eq!(
        open_dataset(&namespace, "test_table")
            .await
            .count_rows(None)
            .await
            .unwrap(),
        2
    );

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    let describe_response = namespace.describe_table(describe_req).await.unwrap();
    assert_eq!(
        describe_response
            .properties
            .as_ref()
            .and_then(|properties| properties.get("owner")),
        Some(&"alice".to_string())
    );
}

#[tokio::test]
async fn test_create_table_with_manifest_overwrite_replaces_existing_table() {
    use lance_namespace::models::{CreateTableRequest, DescribeTableRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(true)
        .dir_listing_enabled(false)
        .build()
        .await
        .unwrap();

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    create_req.properties = Some(HashMap::from([("owner".to_string(), "alice".to_string())]));
    namespace
        .create_table(
            create_req,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    create_req.mode = Some("overwrite".to_string());
    create_req.properties = Some(HashMap::from([("owner".to_string(), "bob".to_string())]));
    let response = namespace
        .create_table(
            create_req,
            bytes::Bytes::from(create_single_row_test_ipc_data()),
        )
        .await
        .unwrap();

    assert_eq!(response.version, Some(2));
    assert_eq!(
        response
            .properties
            .as_ref()
            .and_then(|properties| properties.get("owner")),
        Some(&"bob".to_string())
    );
    assert_eq!(
        open_dataset(&namespace, "test_table")
            .await
            .count_rows(None)
            .await
            .unwrap(),
        1
    );

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    let describe_response = namespace.describe_table(describe_req).await.unwrap();
    assert_eq!(
        describe_response
            .properties
            .as_ref()
            .and_then(|properties| properties.get("owner")),
        Some(&"bob".to_string())
    );
}

#[tokio::test]
async fn test_create_table_with_manifest_invalid_mode_rejected() {
    use lance_namespace::models::CreateTableRequest;

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(true)
        .dir_listing_enabled(false)
        .build()
        .await
        .unwrap();

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    create_req.mode = Some("append".to_string());
    let result = namespace
        .create_table(
            create_req,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await;

    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("Unsupported create_table mode")
    );
}

#[tokio::test]
async fn test_create_table_v1_mode_honors_mode() {
    use lance_namespace::models::CreateTableRequest;

    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();
    let create = |mode: Option<&str>, data: Vec<u8>| {
        let mut request = CreateTableRequest::new();
        request.id = Some(vec!["test_table".to_string()]);
        request.mode = mode.map(str::to_string);
        namespace.create_table(request, bytes::Bytes::from(data))
    };
    let count_rows = async || {
        open_dataset(&namespace, "test_table")
            .await
            .count_rows(None)
            .await
            .unwrap()
    };

    let response = create(None, create_non_empty_test_ipc_data())
        .await
        .unwrap();
    assert_eq!(response.version, Some(1));
    assert_eq!(count_rows().await, 2);

    let err = create(Some("create"), create_single_row_test_ipc_data())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("already exists"), "{err}");

    let response = create(Some("exist_ok"), create_single_row_test_ipc_data())
        .await
        .unwrap();
    assert!(response.location.unwrap().ends_with("test_table.lance"));
    assert_eq!(count_rows().await, 2);

    let response = create(Some("overwrite"), create_single_row_test_ipc_data())
        .await
        .unwrap();
    assert_eq!(response.version, Some(2));
    assert_eq!(count_rows().await, 1);

    let err = create(Some("append"), create_single_row_test_ipc_data())
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("Unsupported create_table mode"),
        "{err}"
    );
}

/// Write a table without a manifest, then open its root with the manifest and
/// directory listing enabled. Reads find the table; the manifest does not have it.
async fn create_table_missing_from_manifest(
    root: &str,
    migration_enabled: bool,
) -> DirectoryNamespace {
    use lance_namespace::models::CreateTableRequest;

    let directory_only = DirectoryNamespaceBuilder::new(root)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();
    let mut request = CreateTableRequest::new();
    request.id = Some(vec!["test_table".to_string()]);
    directory_only
        .create_table(
            request,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();
    DirectoryNamespaceBuilder::new(root)
        .dir_listing_to_manifest_migration_enabled(migration_enabled)
        .build()
        .await
        .unwrap()
}

#[rstest]
#[tokio::test]
async fn test_create_table_modes_for_table_missing_from_manifest(
    #[values(false, true)] migration_enabled: bool,
) {
    use lance_namespace::models::CreateTableRequest;

    let temp_dir = TempStdDir::default();
    let namespace =
        create_table_missing_from_manifest(temp_dir.to_str().unwrap(), migration_enabled).await;
    let create = |mode: Option<&str>| {
        let mut request = CreateTableRequest::new();
        request.id = Some(vec!["test_table".to_string()]);
        request.mode = mode.map(str::to_string);
        namespace.create_table(
            request,
            bytes::Bytes::from(create_single_row_test_ipc_data()),
        )
    };
    let count_rows = async || {
        open_dataset(&namespace, "test_table")
            .await
            .count_rows(None)
            .await
            .unwrap()
    };

    let response = create(Some("exist_ok")).await.unwrap();
    assert!(response.location.unwrap().ends_with("test_table.lance"));
    assert_eq!(count_rows().await, 2);

    let error = create(None).await.unwrap_err();
    assert_eq!(mutation_error_code(error), ErrorCode::TableAlreadyExists);
    assert_eq!(count_rows().await, 2);

    let response = create(Some("overwrite")).await.unwrap();
    assert_eq!(response.version, Some(2));
    assert_eq!(count_rows().await, 1);
}

#[rstest]
#[tokio::test]
async fn test_declare_table_missing_from_manifest_already_exists(
    #[values(false, true)] migration_enabled: bool,
) {
    use lance_namespace::models::DeclareTableRequest;

    let temp_dir = TempStdDir::default();
    let namespace =
        create_table_missing_from_manifest(temp_dir.to_str().unwrap(), migration_enabled).await;
    let mut request = DeclareTableRequest::new();
    request.id = Some(vec!["test_table".to_string()]);
    let error = namespace.declare_table(request).await.unwrap_err();
    assert_eq!(mutation_error_code(error), ErrorCode::TableAlreadyExists);
    let dataset = open_dataset(&namespace, "test_table").await;
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
}

#[tokio::test]
async fn test_create_table_v1_rejects_deregistered_table_in_every_mode() {
    use lance_namespace::models::{CreateTableRequest, DeregisterTableRequest, TableExistsRequest};

    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();
    let create = |mode: Option<&str>| {
        let mut request = CreateTableRequest::new();
        request.id = Some(vec!["test_table".to_string()]);
        request.mode = mode.map(str::to_string);
        namespace.create_table(
            request,
            bytes::Bytes::from(create_single_row_test_ipc_data()),
        )
    };

    let mut request = CreateTableRequest::new();
    request.id = Some(vec!["test_table".to_string()]);
    namespace
        .create_table(
            request,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();
    let mut deregister = DeregisterTableRequest::new();
    deregister.id = Some(vec!["test_table".to_string()]);
    namespace.deregister_table(deregister).await.unwrap();

    let table_uri = temp_dir.join("test_table.lance");
    let table_uri = table_uri.to_str().unwrap();
    for mode in [None, Some("create"), Some("exist_ok"), Some("overwrite")] {
        let err = create(mode).await.unwrap_err();
        assert!(err.to_string().contains("deregistered"), "{mode:?}: {err}");

        // The retained data is untouched and the table stays hidden.
        let dataset = Dataset::open(table_uri).await.unwrap();
        assert_eq!(dataset.version().version, 1, "{mode:?}");
        assert_eq!(dataset.count_rows(None).await.unwrap(), 2, "{mode:?}");
        let mut exists = TableExistsRequest::new();
        exists.id = Some(vec!["test_table".to_string()]);
        assert!(namespace.table_exists(exists).await.is_err(), "{mode:?}");
    }
}

#[rstest]
#[tokio::test]
async fn test_deregister_root_table_hides_and_protects_data(
    #[values(false, true)] migration_enabled: bool,
) {
    use lance_namespace::models::{CreateTableRequest, DeregisterTableRequest};

    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .dir_listing_to_manifest_migration_enabled(migration_enabled)
        .build()
        .await
        .unwrap();

    for name in ["t1", "t2"] {
        let mut create_req = CreateTableRequest::new();
        create_req.id = Some(vec![name.to_string()]);
        namespace
            .create_table(
                create_req,
                bytes::Bytes::from(create_non_empty_test_ipc_data()),
            )
            .await
            .unwrap();
    }

    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["t1".to_string()]);
    namespace
        .deregister_table(deregister_req.clone())
        .await
        .unwrap();

    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    assert_eq!(
        namespace
            .list_tables(list_req.clone())
            .await
            .unwrap()
            .tables,
        vec!["t2".to_string()]
    );
    assert_eq!(
        namespace.list_all_tables(list_req).await.unwrap().tables,
        vec!["t2".to_string()]
    );

    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["t1".to_string()]);
    assert_eq!(
        mutation_error_code(namespace.table_exists(exists_req).await.unwrap_err()),
        ErrorCode::TableNotFound
    );

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["t1".to_string()]);
    assert_eq!(
        mutation_error_code(namespace.describe_table(describe_req).await.unwrap_err()),
        ErrorCode::TableNotFound
    );

    let mut drop_req = DropTableRequest::new();
    drop_req.id = Some(vec!["t1".to_string()]);
    assert_eq!(
        mutation_error_code(namespace.drop_table(drop_req).await.unwrap_err()),
        ErrorCode::TableNotFound
    );

    let table_uri = temp_dir.join("t1.lance");
    let table_uri = table_uri.to_str().unwrap();
    let dataset = Dataset::open(table_uri).await.unwrap();
    assert_eq!(dataset.version().version, 1);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);

    let err = namespace
        .deregister_table(deregister_req)
        .await
        .unwrap_err();
    let msg = err.to_string();
    assert_eq!(mutation_error_code(err), ErrorCode::TableNotFound);
    assert!(msg.contains("already deregistered"), "{msg}");

    for mode in [None, Some("create"), Some("exist_ok"), Some("overwrite")] {
        let mut create_req = CreateTableRequest::new();
        create_req.id = Some(vec!["t1".to_string()]);
        create_req.mode = mode.map(str::to_string);
        let err = namespace
            .create_table(
                create_req,
                bytes::Bytes::from(create_single_row_test_ipc_data()),
            )
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert_eq!(
            mutation_error_code(err),
            ErrorCode::TableAlreadyExists,
            "{mode:?}"
        );
        assert!(msg.contains("deregistered"), "{mode:?}: {msg}");

        let dataset = Dataset::open(table_uri).await.unwrap();
        assert_eq!(dataset.version().version, 1, "{mode:?}");
        assert_eq!(dataset.count_rows(None).await.unwrap(), 2, "{mode:?}");
    }

    let mut invalid_mode_req = CreateTableRequest::new();
    invalid_mode_req.id = Some(vec!["t1".to_string()]);
    invalid_mode_req.mode = Some("invalid_mode".to_string());
    assert_eq!(
        mutation_error_code(
            namespace
                .create_table(
                    invalid_mode_req,
                    bytes::Bytes::from(create_single_row_test_ipc_data()),
                )
                .await
                .unwrap_err()
        ),
        ErrorCode::InvalidInput
    );

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["t1".to_string()]);
    let err = namespace.declare_table(declare_req).await.unwrap_err();
    let msg = err.to_string();
    assert_eq!(mutation_error_code(err), ErrorCode::TableAlreadyExists);
    assert!(msg.contains("deregistered"), "{msg}");
}

#[rstest]
#[tokio::test]
async fn test_reregister_deregistered_root_table(#[values(false, true)] migration_enabled: bool) {
    use lance_namespace::models::{
        CreateNamespaceRequest, CreateTableRequest, DeregisterTableRequest,
    };

    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .dir_listing_to_manifest_migration_enabled(migration_enabled)
        .build()
        .await
        .unwrap();

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["t1".to_string()]);
    namespace
        .create_table(
            create_req,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();

    let mut create_other = CreateTableRequest::new();
    create_other.id = Some(vec!["other".to_string()]);
    namespace
        .create_table(
            create_other,
            bytes::Bytes::from(create_single_row_test_ipc_data()),
        )
        .await
        .unwrap();

    let mut create_ns = CreateNamespaceRequest::new();
    create_ns.id = Some(vec!["ns".to_string()]);
    namespace.create_namespace(create_ns).await.unwrap();

    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["t1".to_string()]);
    namespace
        .deregister_table(deregister_req.clone())
        .await
        .unwrap();

    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["t1".to_string()]);
    assert_eq!(
        mutation_error_code(
            namespace
                .table_exists(exists_req.clone())
                .await
                .unwrap_err()
        ),
        ErrorCode::TableNotFound
    );

    // Registering a different root name at t1.lance must not clear t1's marker.
    namespace
        .register_table(RegisterTableRequest {
            id: Some(vec!["t2".to_string()]),
            ..RegisterTableRequest::new("t1.lance".to_string())
        })
        .await
        .unwrap();
    assert!(temp_dir.join("t1.lance/.lance-deregistered").exists());
    assert_eq!(
        mutation_error_code(
            namespace
                .table_exists(exists_req.clone())
                .await
                .unwrap_err()
        ),
        ErrorCode::TableNotFound
    );

    // Registering t1 at a different path must not clear t1.lance's marker.
    namespace
        .register_table(RegisterTableRequest {
            id: Some(vec!["t1".to_string()]),
            ..RegisterTableRequest::new("other.lance".to_string())
        })
        .await
        .unwrap();
    assert!(temp_dir.join("t1.lance/.lance-deregistered").exists());
    if migration_enabled {
        // In ManifestFirst, a manifest row makes t1 live even with a marker on t1.lance.
        let mut exist_ok_other = CreateTableRequest::new();
        exist_ok_other.id = Some(vec!["t1".to_string()]);
        exist_ok_other.mode = Some("exist_ok".to_string());
        namespace
            .create_table(
                exist_ok_other,
                bytes::Bytes::from(create_non_empty_test_ipc_data()),
            )
            .await
            .unwrap();
        assert_eq!(
            open_dataset(&namespace, "t1")
                .await
                .count_rows(None)
                .await
                .unwrap(),
            1
        );
        assert!(temp_dir.join("t1.lance/.lance-deregistered").exists());
    } else {
        assert_eq!(
            mutation_error_code(
                namespace
                    .table_exists(exists_req.clone())
                    .await
                    .unwrap_err()
            ),
            ErrorCode::TableNotFound
        );
        assert!(temp_dir.join("t1.lance/.lance-deregistered").exists());
    }
    namespace
        .deregister_table(deregister_req.clone())
        .await
        .unwrap();
    assert!(temp_dir.join("t1.lance/.lance-deregistered").exists());
    assert_eq!(
        open_dataset(&namespace, "other")
            .await
            .count_rows(None)
            .await
            .unwrap(),
        1
    );

    // Registering a child alias at t1.lance after deregister must not clear t1's marker.
    namespace
        .register_table(RegisterTableRequest {
            id: Some(vec!["ns".to_string(), "t1".to_string()]),
            ..RegisterTableRequest::new("t1.lance".to_string())
        })
        .await
        .unwrap();
    assert!(temp_dir.join("t1.lance/.lance-deregistered").exists());
    assert_eq!(
        mutation_error_code(
            namespace
                .table_exists(exists_req.clone())
                .await
                .unwrap_err()
        ),
        ErrorCode::TableNotFound
    );

    // Re-registering t1 at its own path restores full access while keeping the
    // on-disk marker to avoid racing a concurrent deregister_table.
    namespace
        .register_table(RegisterTableRequest {
            id: Some(vec!["t1".to_string()]),
            ..RegisterTableRequest::new("t1.lance".to_string())
        })
        .await
        .unwrap();
    assert!(temp_dir.join("t1.lance/.lance-deregistered").exists());
    namespace.table_exists(exists_req.clone()).await.unwrap();

    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    assert!(
        namespace
            .list_tables(list_req)
            .await
            .unwrap()
            .tables
            .contains(&"t1".to_string())
    );
    assert_eq!(
        open_dataset(&namespace, "t1")
            .await
            .count_rows(None)
            .await
            .unwrap(),
        2
    );

    let mut exist_ok = CreateTableRequest::new();
    exist_ok.id = Some(vec!["t1".to_string()]);
    exist_ok.mode = Some("exist_ok".to_string());
    namespace
        .create_table(
            exist_ok,
            bytes::Bytes::from(create_single_row_test_ipc_data()),
        )
        .await
        .unwrap();
    assert_eq!(
        open_dataset(&namespace, "t1")
            .await
            .count_rows(None)
            .await
            .unwrap(),
        2
    );

    let mut overwrite = CreateTableRequest::new();
    overwrite.id = Some(vec!["t1".to_string()]);
    overwrite.mode = Some("overwrite".to_string());
    namespace
        .create_table(
            overwrite,
            bytes::Bytes::from(create_single_row_test_ipc_data()),
        )
        .await
        .unwrap();
    assert_eq!(
        open_dataset(&namespace, "t1")
            .await
            .count_rows(None)
            .await
            .unwrap(),
        1
    );

    namespace.deregister_table(deregister_req).await.unwrap();
    assert_eq!(
        mutation_error_code(namespace.table_exists(exists_req).await.unwrap_err()),
        ErrorCode::TableNotFound
    );
    let mut drop_req = DropTableRequest::new();
    drop_req.id = Some(vec!["t1".to_string()]);
    assert_eq!(
        mutation_error_code(namespace.drop_table(drop_req.clone()).await.unwrap_err()),
        ErrorCode::TableNotFound
    );
    let table_uri = temp_dir.join("t1.lance");
    assert_eq!(
        Dataset::open(table_uri.to_str().unwrap())
            .await
            .unwrap()
            .count_rows(None)
            .await
            .unwrap(),
        1
    );

    // Re-registering again and dropping removes both the table directory and marker.
    namespace
        .register_table(RegisterTableRequest {
            id: Some(vec!["t1".to_string()]),
            ..RegisterTableRequest::new("t1.lance".to_string())
        })
        .await
        .unwrap();
    assert!(table_uri.join(".lance-deregistered").exists());
    // Remove earlier alias registrations on t1.lance so drop_table's overlap guard allows the drop.
    for alias_id in [
        vec!["t2".to_string()],
        vec!["ns".to_string(), "t1".to_string()],
    ] {
        let mut alias_deregister = DeregisterTableRequest::new();
        alias_deregister.id = Some(alias_id);
        namespace.deregister_table(alias_deregister).await.unwrap();
    }
    assert!(table_uri.join(".lance-deregistered").exists());
    namespace.drop_table(drop_req).await.unwrap();
    assert!(!table_uri.exists());
    assert!(!table_uri.join(".lance-deregistered").exists());
}

#[rstest]
#[tokio::test]
async fn test_deregister_root_table_missing_from_manifest(
    #[values(false, true)] migration_enabled: bool,
) {
    use lance_namespace::models::{CreateTableRequest, DeregisterTableRequest};

    let temp_dir = TempStdDir::default();
    let namespace =
        create_table_missing_from_manifest(temp_dir.to_str().unwrap(), migration_enabled).await;

    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["test_table".to_string()]);
    namespace.deregister_table(deregister_req).await.unwrap();

    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    assert!(
        namespace
            .list_tables(list_req)
            .await
            .unwrap()
            .tables
            .is_empty()
    );

    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["test_table".to_string()]);
    assert_eq!(
        mutation_error_code(namespace.table_exists(exists_req).await.unwrap_err()),
        ErrorCode::TableNotFound
    );

    let mut drop_req = DropTableRequest::new();
    drop_req.id = Some(vec!["test_table".to_string()]);
    assert_eq!(
        mutation_error_code(namespace.drop_table(drop_req).await.unwrap_err()),
        ErrorCode::TableNotFound
    );

    let table_uri = temp_dir.join("test_table.lance");
    let dataset = Dataset::open(table_uri.to_str().unwrap()).await.unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    create_req.mode = Some("overwrite".to_string());
    let err = namespace
        .create_table(
            create_req,
            bytes::Bytes::from(create_single_row_test_ipc_data()),
        )
        .await
        .unwrap_err();
    let msg = err.to_string();
    assert_eq!(mutation_error_code(err), ErrorCode::TableAlreadyExists);
    assert!(msg.contains("deregistered"), "{msg}");

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    let err = namespace.declare_table(declare_req).await.unwrap_err();
    let msg = err.to_string();
    assert_eq!(mutation_error_code(err), ErrorCode::TableAlreadyExists);
    assert!(msg.contains("deregistered"), "{msg}");
}

#[rstest]
#[tokio::test]
async fn test_deregister_root_table_declared_only(#[values(false, true)] migration_enabled: bool) {
    use lance_namespace::models::{CreateTableRequest, DeregisterTableRequest};

    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .dir_listing_to_manifest_migration_enabled(migration_enabled)
        .build()
        .await
        .unwrap();

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["t1".to_string()]);
    namespace.declare_table(declare_req.clone()).await.unwrap();

    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["t1".to_string()]);
    namespace.deregister_table(deregister_req).await.unwrap();

    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    list_req.include_declared = Some(true);
    assert!(
        namespace
            .list_tables(list_req)
            .await
            .unwrap()
            .tables
            .is_empty()
    );

    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["t1".to_string()]);
    assert_eq!(
        mutation_error_code(namespace.table_exists(exists_req).await.unwrap_err()),
        ErrorCode::TableNotFound
    );

    let mut drop_req = DropTableRequest::new();
    drop_req.id = Some(vec!["t1".to_string()]);
    assert_eq!(
        mutation_error_code(namespace.drop_table(drop_req).await.unwrap_err()),
        ErrorCode::TableNotFound
    );

    assert_eq!(
        mutation_error_code(namespace.declare_table(declare_req).await.unwrap_err()),
        ErrorCode::TableAlreadyExists
    );

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["t1".to_string()]);
    assert_eq!(
        mutation_error_code(
            namespace
                .create_table(
                    create_req,
                    bytes::Bytes::from(create_single_row_test_ipc_data()),
                )
                .await
                .unwrap_err()
        ),
        ErrorCode::TableAlreadyExists
    );
}

#[rstest]
#[tokio::test]
async fn test_deregister_root_table_keeps_child_alias_readable(
    #[values(false, true)] migration_enabled: bool,
) {
    use lance_namespace::models::{CreateTableRequest, DeregisterTableRequest};

    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .dir_listing_to_manifest_migration_enabled(migration_enabled)
        .build()
        .await
        .unwrap();

    let mut create_ns_req = CreateNamespaceRequest::new();
    create_ns_req.id = Some(vec!["ns1".to_string()]);
    namespace.create_namespace(create_ns_req).await.unwrap();

    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["t1".to_string()]);
    namespace
        .create_table(
            create_req,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();

    namespace
        .register_table(RegisterTableRequest {
            id: Some(vec!["ns1".to_string(), "alias".to_string()]),
            ..RegisterTableRequest::new("t1.lance".to_string())
        })
        .await
        .unwrap();

    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["t1".to_string()]);
    namespace.deregister_table(deregister_req).await.unwrap();

    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["t1".to_string()]);
    assert_eq!(
        mutation_error_code(namespace.table_exists(exists_req).await.unwrap_err()),
        ErrorCode::TableNotFound
    );

    let mut drop_req = DropTableRequest::new();
    drop_req.id = Some(vec!["t1".to_string()]);
    assert_eq!(
        mutation_error_code(namespace.drop_table(drop_req).await.unwrap_err()),
        ErrorCode::TableNotFound
    );

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["ns1".to_string(), "alias".to_string()]);
    let described = namespace.describe_table(describe_req).await.unwrap();
    let alias_uri = described.table_uri.unwrap();
    let dataset = Dataset::open(&alias_uri).await.unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
}

#[tokio::test]
async fn test_deregister_root_table_custom_location_leaves_other_dirs_unmarked() {
    use lance_namespace::models::{CreateTableRequest, DeregisterTableRequest};

    // Migration mode: registered t1 points to other.lance while unmigrated t1.lance exists.
    let migration_dir = TempStdDir::default();
    let migration_root = migration_dir.to_str().unwrap();
    let v1 = DirectoryNamespaceBuilder::new(migration_root)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();
    let mut create_t1 = CreateTableRequest::new();
    create_t1.id = Some(vec!["t1".to_string()]);
    v1.create_table(
        create_t1,
        bytes::Bytes::from(create_single_row_test_ipc_data()),
    )
    .await
    .unwrap();

    let migration_ns = DirectoryNamespaceBuilder::new(migration_root)
        .dir_listing_to_manifest_migration_enabled(true)
        .build()
        .await
        .unwrap();
    let mut create_other = CreateTableRequest::new();
    create_other.id = Some(vec!["other".to_string()]);
    migration_ns
        .create_table(
            create_other,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();
    migration_ns
        .register_table(RegisterTableRequest {
            id: Some(vec!["t1".to_string()]),
            ..RegisterTableRequest::new("other.lance".to_string())
        })
        .await
        .unwrap();

    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["t1".to_string()]);
    migration_ns
        .deregister_table(deregister_req.clone())
        .await
        .unwrap();
    assert!(!migration_dir.join("t1.lance/.lance-deregistered").exists());
    assert!(
        !migration_dir
            .join("other.lance/.lance-deregistered")
            .exists()
    );
    assert_eq!(
        open_dataset(&migration_ns, "other")
            .await
            .count_rows(None)
            .await
            .unwrap(),
        2
    );
    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["t1".to_string()]);
    let t1_uri = migration_ns
        .describe_table(describe_req)
        .await
        .unwrap()
        .table_uri
        .unwrap();
    assert!(t1_uri.ends_with("t1.lance"), "{t1_uri}");
    assert_eq!(
        Dataset::open(&t1_uri)
            .await
            .unwrap()
            .count_rows(None)
            .await
            .unwrap(),
        1
    );

    // Default mode: registered t1 points to other.lance with no t1.lance directory on disk.
    let default_dir = TempStdDir::default();
    let default_ns = DirectoryNamespaceBuilder::new(default_dir.to_str().unwrap())
        .dir_listing_to_manifest_migration_enabled(false)
        .build()
        .await
        .unwrap();
    let mut create_other = CreateTableRequest::new();
    create_other.id = Some(vec!["other".to_string()]);
    default_ns
        .create_table(
            create_other,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();
    default_ns
        .register_table(RegisterTableRequest {
            id: Some(vec!["t1".to_string()]),
            ..RegisterTableRequest::new("other.lance".to_string())
        })
        .await
        .unwrap();

    default_ns
        .deregister_table(deregister_req.clone())
        .await
        .unwrap();
    assert!(!default_dir.join("t1.lance").exists());
    assert!(!default_dir.join("other.lance/.lance-deregistered").exists());
    assert_eq!(
        open_dataset(&default_ns, "other")
            .await
            .count_rows(None)
            .await
            .unwrap(),
        2
    );

    // Default mode with both unmigrated t1.lance and unmigrated other.lance on disk,
    // plus registered t1 -> other.lance: deregister must remove the manifest row so a
    // subsequent drop_table(t1) cannot delete other.lance.
    let b2_dir = TempStdDir::default();
    let b2_root = b2_dir.to_str().unwrap();
    let b2_v1 = DirectoryNamespaceBuilder::new(b2_root)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();
    let mut create_t1 = CreateTableRequest::new();
    create_t1.id = Some(vec!["t1".to_string()]);
    b2_v1
        .create_table(
            create_t1,
            bytes::Bytes::from(create_single_row_test_ipc_data()),
        )
        .await
        .unwrap();
    let mut create_other = CreateTableRequest::new();
    create_other.id = Some(vec!["other".to_string()]);
    b2_v1
        .create_table(
            create_other,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();

    let b2_ns = DirectoryNamespaceBuilder::new(b2_root)
        .dir_listing_to_manifest_migration_enabled(false)
        .build()
        .await
        .unwrap();
    b2_ns
        .register_table(RegisterTableRequest {
            id: Some(vec!["t1".to_string()]),
            ..RegisterTableRequest::new("other.lance".to_string())
        })
        .await
        .unwrap();

    let b2_resp = b2_ns.deregister_table(deregister_req).await.unwrap();
    let b2_location = b2_resp.location.unwrap();
    assert!(b2_location.ends_with("t1.lance"), "{b2_location}");
    assert!(b2_dir.join("t1.lance/.lance-deregistered").exists());
    assert!(!b2_dir.join("other.lance/.lance-deregistered").exists());
    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["t1".to_string()]);
    assert_eq!(
        mutation_error_code(b2_ns.table_exists(exists_req).await.unwrap_err()),
        ErrorCode::TableNotFound
    );
    let mut drop_req = DropTableRequest::new();
    drop_req.id = Some(vec!["t1".to_string()]);
    assert_eq!(
        mutation_error_code(b2_ns.drop_table(drop_req).await.unwrap_err()),
        ErrorCode::TableNotFound
    );
    let other_uri = b2_dir.join("other.lance");
    assert_eq!(
        Dataset::open(other_uri.to_str().unwrap())
            .await
            .unwrap()
            .count_rows(None)
            .await
            .unwrap(),
        2
    );
}

#[rstest]
#[tokio::test]
async fn test_deregister_root_table_special_chars(#[values(false, true)] migration_enabled: bool) {
    use lance_namespace::models::{CreateTableRequest, DeregisterTableRequest};

    let temp_dir = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .dir_listing_to_manifest_migration_enabled(migration_enabled)
        .build()
        .await
        .unwrap();

    for name in ["team$people", "t[1]"] {
        let mut create_req = CreateTableRequest::new();
        create_req.id = Some(vec![name.to_string()]);
        namespace
            .create_table(
                create_req,
                bytes::Bytes::from(create_non_empty_test_ipc_data()),
            )
            .await
            .unwrap();

        let mut deregister_req = DeregisterTableRequest::new();
        deregister_req.id = Some(vec![name.to_string()]);
        let response = namespace.deregister_table(deregister_req).await.unwrap();
        let location = response.location.unwrap();

        let mut exists_req = TableExistsRequest::new();
        exists_req.id = Some(vec![name.to_string()]);
        assert_eq!(
            mutation_error_code(
                namespace
                    .table_exists(exists_req.clone())
                    .await
                    .unwrap_err()
            ),
            ErrorCode::TableNotFound,
            "{name}"
        );

        let mut list_req = ListTablesRequest::new();
        list_req.id = Some(vec![]);
        assert!(
            !namespace
                .list_tables(list_req)
                .await
                .unwrap()
                .tables
                .contains(&name.to_string()),
            "{name}"
        );

        let mut drop_req = DropTableRequest::new();
        drop_req.id = Some(vec![name.to_string()]);
        assert_eq!(
            mutation_error_code(namespace.drop_table(drop_req).await.unwrap_err()),
            ErrorCode::TableNotFound,
            "{name}"
        );

        let dataset = Dataset::open(&location).await.unwrap();
        assert_eq!(dataset.count_rows(None).await.unwrap(), 2, "{name}");

        if name == "t[1]" {
            std::fs::remove_file(temp_dir.join("t[1].lance/.lance-deregistered")).unwrap();
            let legacy_dir = temp_dir.join("t%5B1%5D.lance");
            std::fs::create_dir_all(&legacy_dir).unwrap();
            let legacy_marker = legacy_dir.join(".lance-deregistered");
            std::fs::write(&legacy_marker, b"").unwrap();
            assert_eq!(
                mutation_error_code(
                    namespace
                        .table_exists(exists_req.clone())
                        .await
                        .unwrap_err()
                ),
                ErrorCode::TableNotFound
            );
            namespace
                .register_table(RegisterTableRequest {
                    id: Some(vec!["t[1]".to_string()]),
                    ..RegisterTableRequest::new("t[1].lance".to_string())
                })
                .await
                .unwrap();
            assert!(legacy_marker.exists());
            namespace.table_exists(exists_req).await.unwrap();
            let mut drop_req = DropTableRequest::new();
            drop_req.id = Some(vec!["t[1]".to_string()]);
            namespace.drop_table(drop_req).await.unwrap();
            assert!(!legacy_marker.exists());
            assert!(!temp_dir.join("t[1].lance").exists());
        }
    }
}

#[tokio::test]
async fn test_merge_insert_into_declared_table_v1_mode_creates_table() {
    use lance_namespace::models::{
        DeclareTableRequest, DescribeTableRequest, ListTablesRequest, MergeInsertIntoTableRequest,
    };

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    namespace.declare_table(declare_req).await.unwrap();

    let mut merge_req = MergeInsertIntoTableRequest::new();
    merge_req.id = Some(vec!["test_table".to_string()]);
    merge_req.on = Some(vec!["id".to_string()]);
    let response = namespace
        .merge_insert_into_table(
            merge_req,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();

    assert_eq!(response.num_inserted_rows, Some(2));
    assert_eq!(response.num_updated_rows, Some(0));

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    describe_req.load_detailed_metadata = Some(true);
    let describe_response = namespace.describe_table(describe_req).await.unwrap();
    assert_eq!(describe_response.is_only_declared, Some(false));
    assert_eq!(describe_response.version, Some(1));

    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    list_req.include_declared = Some(false);
    assert_eq!(
        namespace.list_tables(list_req).await.unwrap().tables,
        vec!["test_table".to_string()]
    );
}

#[tokio::test]
async fn test_merge_insert_into_declared_table_with_manifest_creates_table() {
    use lance_namespace::models::{
        DeclareTableRequest, DescribeTableRequest, ListTablesRequest, MergeInsertIntoTableRequest,
    };

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(true)
        .dir_listing_enabled(false)
        .build()
        .await
        .unwrap();

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    namespace.declare_table(declare_req).await.unwrap();

    let mut merge_req = MergeInsertIntoTableRequest::new();
    merge_req.id = Some(vec!["test_table".to_string()]);
    merge_req.on = Some(vec!["id".to_string()]);
    let response = namespace
        .merge_insert_into_table(
            merge_req,
            bytes::Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();

    assert_eq!(response.num_inserted_rows, Some(2));
    assert_eq!(response.num_updated_rows, Some(0));

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    describe_req.load_detailed_metadata = Some(true);
    let describe_response = namespace.describe_table(describe_req).await.unwrap();
    assert_eq!(describe_response.is_only_declared, Some(false));
    assert_eq!(describe_response.version, Some(1));

    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    list_req.include_declared = Some(false);
    assert_eq!(
        namespace.list_tables(list_req).await.unwrap().tables,
        vec!["test_table".to_string()]
    );
}

/// `(region, id, value)` rows, for merge inserts keyed on `region` + `id`.
///
/// `region` is nullable so tests can cover a NULL in one half of the key.
fn create_composite_key_ipc_data(rows: &[(Option<&str>, i32, &str)]) -> Vec<u8> {
    use arrow::array::{Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
    use arrow::record_batch::RecordBatch;

    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("region", DataType::Utf8, true),
        Field::new("id", DataType::Int32, false),
        Field::new("value", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from_iter(
                rows.iter().map(|(region, _, _)| *region),
            )),
            Arc::new(Int32Array::from_iter_values(
                rows.iter().map(|(_, id, _)| *id),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|(_, _, value)| *value),
            )),
        ],
    )
    .unwrap();
    create_ipc_data_from_batches(schema, vec![batch])
}

/// `test_table`'s rows as `(region, id, value)`, sorted for a stable comparison.
async fn read_composite_key_rows(root: &str) -> Vec<(Option<String>, i32, String)> {
    use arrow::array::Array;

    let dataset = Dataset::open(&format!("{}/test_table.lance", root))
        .await
        .unwrap();
    let batch = dataset.scan().try_into_batch().await.unwrap();
    let regions = batch["region"]
        .as_any()
        .downcast_ref::<arrow::array::StringArray>()
        .unwrap();
    let ids = batch["id"]
        .as_any()
        .downcast_ref::<arrow::array::Int32Array>()
        .unwrap();
    let values = batch["value"]
        .as_any()
        .downcast_ref::<arrow::array::StringArray>()
        .unwrap();

    let mut rows: Vec<_> = (0..batch.num_rows())
        .map(|row| {
            (
                regions
                    .is_valid(row)
                    .then(|| regions.value(row).to_string()),
                ids.value(row),
                values.value(row).to_string(),
            )
        })
        .collect();
    rows.sort_unstable();
    rows
}

#[tokio::test]
async fn test_merge_insert_matches_on_every_column_of_a_composite_key() {
    use lance_namespace::models::{DeclareTableRequest, MergeInsertIntoTableRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();
    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    namespace.declare_table(declare_req).await.unwrap();

    let seed = create_composite_key_ipc_data(&[
        (Some("us"), 1, "a"),
        (Some("us"), 2, "b"),
        (Some("eu"), 1, "c"),
    ]);
    let mut merge_req = MergeInsertIntoTableRequest::new();
    merge_req.id = Some(vec!["test_table".to_string()]);
    merge_req.on = Some(vec!["region".to_string(), "id".to_string()]);
    namespace
        .merge_insert_into_table(merge_req, bytes::Bytes::from(seed))
        .await
        .unwrap();

    // ("us", 1) matches an existing row; ("eu", 2) matches nothing even though a row
    // with region "eu" and a row with id 2 both exist.
    let mut merge_req = MergeInsertIntoTableRequest::new();
    merge_req.id = Some(vec!["test_table".to_string()]);
    merge_req.on = Some(vec!["region".to_string(), "id".to_string()]);
    merge_req.when_matched_update_all = Some(true);
    let response = namespace
        .merge_insert_into_table(
            merge_req,
            bytes::Bytes::from(create_composite_key_ipc_data(&[
                (Some("us"), 1, "updated"),
                (Some("eu"), 2, "inserted"),
            ])),
        )
        .await
        .unwrap();

    assert_eq!(response.num_updated_rows, Some(1));
    assert_eq!(response.num_inserted_rows, Some(1));

    assert_eq!(
        read_composite_key_rows(temp_path).await,
        vec![
            // ("eu", 1) keeps its value: matching on `id` alone would have clobbered it.
            (Some("eu".into()), 1, "c".into()),
            (Some("eu".into()), 2, "inserted".into()),
            (Some("us".into()), 1, "updated".into()),
            (Some("us".into()), 2, "b".into()),
        ]
    );
}

/// Core switches NULL join semantics on the arity of the match key
/// (`merge_insert.rs`, `NullEquality`): a single-column key treats NULL as equal to
/// NULL, while a composite key uses standard SQL equality, under which it is not. So
/// adding a second key column changes whether NULL-keyed rows match at all.
#[tokio::test]
async fn test_merge_insert_composite_key_never_matches_a_null_key_column() {
    use lance_namespace::models::{DeclareTableRequest, MergeInsertIntoTableRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();
    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    namespace.declare_table(declare_req).await.unwrap();

    let mut merge_req = MergeInsertIntoTableRequest::new();
    merge_req.id = Some(vec!["test_table".to_string()]);
    merge_req.on = Some(vec!["region".to_string(), "id".to_string()]);
    namespace
        .merge_insert_into_table(
            merge_req,
            bytes::Bytes::from(create_composite_key_ipc_data(&[
                (None, 1, "seeded"),
                (Some("us"), 1, "us-seeded"),
            ])),
        )
        .await
        .unwrap();

    let mut merge_req = MergeInsertIntoTableRequest::new();
    merge_req.id = Some(vec!["test_table".to_string()]);
    merge_req.on = Some(vec!["region".to_string(), "id".to_string()]);
    merge_req.when_matched_update_all = Some(true);
    let response = namespace
        .merge_insert_into_table(
            merge_req,
            bytes::Bytes::from(create_composite_key_ipc_data(&[(None, 1, "not-a-match")])),
        )
        .await
        .unwrap();

    // The incoming row is byte-identical to the seeded one, and still does not match.
    assert_eq!(response.num_updated_rows, Some(0));
    assert_eq!(response.num_inserted_rows, Some(1));

    assert_eq!(
        read_composite_key_rows(temp_path).await,
        vec![
            (None, 1, "not-a-match".into()),
            (None, 1, "seeded".into()),
            (Some("us".into()), 1, "us-seeded".into()),
        ]
    );
}

#[rstest::rstest]
#[case::missing(None, "'on' field is required")]
#[case::empty(Some(vec![]), "must name at least one column")]
#[case::duplicate(
    Some(vec!["region".to_string(), "region".to_string()]),
    "names column 'region' more than once"
)]
#[tokio::test]
async fn test_merge_insert_rejects_an_invalid_on_key(
    #[case] on: Option<Vec<String>>,
    #[case] expected_message: &str,
) {
    use lance_namespace::models::{DeclareTableRequest, MergeInsertIntoTableRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();
    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    namespace.declare_table(declare_req).await.unwrap();

    let mut merge_req = MergeInsertIntoTableRequest::new();
    merge_req.id = Some(vec!["test_table".to_string()]);
    merge_req.on = on;
    let error = namespace
        .merge_insert_into_table(
            merge_req,
            bytes::Bytes::from(create_composite_key_ipc_data(&[(Some("us"), 1, "a")])),
        )
        .await
        .unwrap_err();

    let lance_core::Error::Namespace { source, .. } = &error else {
        panic!("expected a Namespace error, got: {}", error);
    };
    let ns_err = source
        .downcast_ref::<NamespaceError>()
        .expect("expected a NamespaceError source");
    assert_eq!(ns_err.code(), lance_namespace::ErrorCode::InvalidInput);
    assert!(
        error.to_string().contains(expected_message),
        "unexpected error message: {error}"
    );
}

#[tokio::test]
async fn test_declare_table_with_manifest() {
    use lance_namespace::models::{
        DeclareTableRequest, DescribeTableRequest, ListTablesRequest, TableExistsRequest,
    };

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    // Create namespace with manifest
    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(true)
        .dir_listing_enabled(false)
        .build()
        .await
        .unwrap();

    // Declare a table
    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    declare_req.properties = Some(HashMap::from([("owner".to_string(), "alice".to_string())]));
    let response = namespace.declare_table(declare_req).await.unwrap();

    // Should return location
    assert!(response.location.is_some());
    assert_eq!(
        response
            .properties
            .as_ref()
            .and_then(|properties| properties.get("owner")),
        Some(&"alice".to_string())
    );

    // Table should exist in manifest
    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["test_table".to_string()]);
    assert!(namespace.table_exists(exists_req).await.is_ok());

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    let describe_response = namespace.describe_table(describe_req).await.unwrap();
    assert_eq!(describe_response.is_only_declared, None);

    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    describe_req.check_declared = Some(true);
    let describe_response = namespace.describe_table(describe_req).await.unwrap();
    assert_eq!(describe_response.is_only_declared, Some(true));
    assert_eq!(
        describe_response
            .properties
            .as_ref()
            .and_then(|properties| properties.get("owner")),
        Some(&"alice".to_string())
    );

    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    assert_eq!(
        namespace
            .list_tables(list_req.clone())
            .await
            .unwrap()
            .tables,
        vec!["test_table".to_string()]
    );
    list_req.include_declared = Some(false);
    assert!(
        namespace
            .list_tables(list_req)
            .await
            .unwrap()
            .tables
            .is_empty()
    );
}

#[tokio::test]
async fn test_declare_table_with_manifest_marker_already_exists() {
    // Pre-existing .lance-reserved (concurrent/incomplete declare) must map to
    // TableAlreadyExists, not Internal.
    use lance_namespace::error::ErrorCode;
    use lance_namespace::models::DeclareTableRequest;

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(true)
        .dir_listing_enabled(true)
        .build()
        .await
        .unwrap();

    let table_dir = temp_dir.join("test_table.lance");
    std::fs::create_dir_all(&table_dir).unwrap();
    std::fs::write(table_dir.join(".lance-reserved"), b"reserved").unwrap();

    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    let err = namespace
        .declare_table(declare_req)
        .await
        .expect_err("declare with existing marker must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("already exists") || msg.contains("TableAlreadyExists"),
        "expected TableAlreadyExists, got: {msg}"
    );
    assert_eq!(
        mutation_error_code(err),
        ErrorCode::TableAlreadyExists,
        "expected TableAlreadyExists error code"
    );

    // A namespace holding the name is the same conflict, and the declare
    // must leave no marker behind.
    let mut create_req = CreateNamespaceRequest::new();
    create_req.id = Some(vec!["taken".to_string()]);
    namespace.create_namespace(create_req).await.unwrap();
    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["taken".to_string()]);
    let err = namespace
        .declare_table(declare_req)
        .await
        .expect_err("declare over a namespace must fail");
    assert_eq!(mutation_error_code(err), ErrorCode::TableAlreadyExists);
    assert!(!temp_dir.join("taken.lance").exists());
}

#[tokio::test]
async fn test_declare_table_when_table_exists() {
    use lance_namespace::models::DeclareTableRequest;

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .build()
        .await
        .unwrap();

    // First create a table with actual data
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    namespace
        .create_table(create_req, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Try to declare the same table - should fail because it already has data
    let mut declare_req = DeclareTableRequest::new();
    declare_req.id = Some(vec!["test_table".to_string()]);
    let result = namespace.declare_table(declare_req).await;
    assert!(result.is_err());
}

// ============================================================
// Tests for deregister_table in V1 mode
// ============================================================

#[tokio::test]
async fn test_deregister_table_v1_mode() {
    use lance_namespace::models::{DeregisterTableRequest, TableExistsRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    // Create namespace in V1 mode (no manifest, with dir listing)
    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .dir_listing_enabled(true)
        .build()
        .await
        .unwrap();

    // Create a table with data
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    namespace
        .create_table(create_req, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Verify table exists
    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["test_table".to_string()]);
    assert!(namespace.table_exists(exists_req.clone()).await.is_ok());

    // Deregister the table
    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["test_table".to_string()]);
    let response = namespace.deregister_table(deregister_req).await.unwrap();

    // Should return location
    assert!(response.location.is_some());
    let location = response.location.as_ref().unwrap();
    assert!(location.contains("test_table"));

    // Table should no longer exist (deregistered)
    let result = namespace.table_exists(exists_req).await;
    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("deregistered"));

    // Physical data should still exist
    let dataset = Dataset::open(location).await;
    assert!(dataset.is_ok(), "Physical table data should still exist");
}

#[tokio::test]
async fn test_deregister_table_v1_already_deregistered() {
    use lance_namespace::models::DeregisterTableRequest;

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .dir_listing_enabled(true)
        .build()
        .await
        .unwrap();

    // Create a table
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    namespace
        .create_table(create_req, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Deregister once
    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["test_table".to_string()]);
    namespace
        .deregister_table(deregister_req.clone())
        .await
        .unwrap();

    // Try to deregister again - should fail
    let result = namespace.deregister_table(deregister_req).await;
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("already deregistered")
    );
}

// ============================================================
// Tests for list_tables skipping deregistered tables
// ============================================================

#[tokio::test]
async fn test_list_tables_skips_deregistered_v1() {
    use lance_namespace::models::DeregisterTableRequest;

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .dir_listing_enabled(true)
        .build()
        .await
        .unwrap();

    // Create two tables
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);

    let mut create_req1 = CreateTableRequest::new();
    create_req1.id = Some(vec!["table1".to_string()]);
    namespace
        .create_table(create_req1, bytes::Bytes::from(ipc_data.clone()))
        .await
        .unwrap();

    let mut create_req2 = CreateTableRequest::new();
    create_req2.id = Some(vec!["table2".to_string()]);
    namespace
        .create_table(create_req2, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // List tables - should see both (root namespace = empty vec)
    let mut list_req = ListTablesRequest::new();
    list_req.id = Some(vec![]);
    let list_response = namespace.list_tables(list_req.clone()).await.unwrap();
    assert_eq!(list_response.tables.len(), 2);

    // Deregister table1
    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["table1".to_string()]);
    namespace.deregister_table(deregister_req).await.unwrap();

    // List tables - should only see table2
    let list_response = namespace.list_tables(list_req).await.unwrap();
    assert_eq!(list_response.tables.len(), 1);
    assert!(list_response.tables.contains(&"table2".to_string()));
    assert!(!list_response.tables.contains(&"table1".to_string()));
}

// ============================================================
// Tests for describe_table and table_exists with deregistered tables
// ============================================================

#[tokio::test]
async fn test_describe_table_fails_for_deregistered_v1() {
    use lance_namespace::models::{DeregisterTableRequest, DescribeTableRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .dir_listing_enabled(true)
        .build()
        .await
        .unwrap();

    // Create a table
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    namespace
        .create_table(create_req, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Describe should work before deregistration
    let mut describe_req = DescribeTableRequest::new();
    describe_req.id = Some(vec!["test_table".to_string()]);
    assert!(namespace.describe_table(describe_req.clone()).await.is_ok());

    // Deregister
    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["test_table".to_string()]);
    namespace.deregister_table(deregister_req).await.unwrap();

    // Describe should fail after deregistration
    let result = namespace.describe_table(describe_req).await;
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err, Error::Namespace { .. }));
    let err_msg = err.to_string();
    assert!(err_msg.contains("deregistered"));
    assert!(err_msg.contains("table id 'test_table'"));
}

#[tokio::test]
async fn test_table_exists_fails_for_deregistered_v1() {
    use lance_namespace::models::{DeregisterTableRequest, TableExistsRequest};

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .dir_listing_enabled(true)
        .build()
        .await
        .unwrap();

    // Create a table
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    namespace
        .create_table(create_req, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Table exists should work before deregistration
    let mut exists_req = TableExistsRequest::new();
    exists_req.id = Some(vec!["test_table".to_string()]);
    assert!(namespace.table_exists(exists_req.clone()).await.is_ok());

    // Deregister
    let mut deregister_req = DeregisterTableRequest::new();
    deregister_req.id = Some(vec!["test_table".to_string()]);
    namespace.deregister_table(deregister_req).await.unwrap();

    // Table exists should fail after deregistration
    let result = namespace.table_exists(exists_req).await;
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(matches!(err, Error::Namespace { .. }));
    let err_msg = err.to_string();
    assert!(err_msg.contains("deregistered"));
    assert!(err_msg.contains("table id 'test_table'"));
}

#[tokio::test]
async fn test_atomic_table_status_check() {
    // This test verifies that the TableStatus check is atomic
    // by ensuring a single directory listing is used

    let temp_dir = TempStdDir::default();
    let temp_path = temp_dir.to_str().unwrap();

    let namespace = DirectoryNamespaceBuilder::new(temp_path)
        .manifest_enabled(false)
        .dir_listing_enabled(true)
        .build()
        .await
        .unwrap();

    // Create a table
    let schema = create_test_schema();
    let ipc_data = create_test_ipc_data(&schema);
    let mut create_req = CreateTableRequest::new();
    create_req.id = Some(vec!["test_table".to_string()]);
    namespace
        .create_table(create_req, bytes::Bytes::from(ipc_data))
        .await
        .unwrap();

    // Table status should show exists=true, is_deregistered=false
    let status = namespace.check_table_status("test_table").await.unwrap();
    assert!(status.exists);
    assert!(!status.is_deregistered);
    assert!(!status.has_reserved_file);
}

/// The namespace root as a filesystem path or as a `file://` URI.
fn root_location(dir: &std::path::Path, as_uri: bool) -> String {
    if as_uri {
        Url::from_directory_path(dir).unwrap().to_string()
    } else {
        dir.to_str().unwrap().to_string()
    }
}

/// A root table lives at `{name}.lance`, so a name that is not one path segment
/// must be refused before it can reach another table's directory or leave the root.
/// Manifest mode encodes the URI segment, so it keeps names with URI delimiters.
#[rstest]
#[tokio::test]
async fn test_root_table_name_must_be_one_path_segment(
    #[values(false, true)] manifest_enabled: bool,
    #[values(false, true)] root_as_uri: bool,
    #[values(
        "../escape",
        "./v",
        "x/../v",
        "a/b",
        "a\\b",
        "v\n",
        "\tv",
        "v.lance#",
        "v.lance?x",
        "a%2Fb"
    )]
    name: &str,
) {
    let temp = TempStdDir::default();
    let root = temp.join("root");
    std::fs::create_dir_all(&root).unwrap();
    let namespace = DirectoryNamespaceBuilder::new(root_location(&root, root_as_uri))
        .manifest_enabled(manifest_enabled)
        .dir_listing_enabled(true)
        .build()
        .await
        .unwrap();
    create_scalar_table(&namespace, "v").await;
    let mut expected_tables = vec!["v.lance".to_string()];
    if manifest_enabled && name.contains(['?', '#', '%']) {
        create_scalar_table(&namespace, name).await;
        expected_tables.push(format!("{name}.lance"));
    } else {
        assert_refused(&namespace, name).await;
    }
    let mut entries: Vec<_> = std::fs::read_dir(&temp)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    entries.sort();
    assert_eq!(entries, ["root"]);
    let mut tables: Vec<_> = std::fs::read_dir(&root)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name != "__manifest")
        .collect();
    tables.sort();
    expected_tables.sort();
    assert_eq!(tables, expected_tables);
    assert_eq!(open_dataset(&namespace, "v").await.version().version, 1);
}

async fn assert_refused(namespace: &DirectoryNamespace, name: &str) {
    let id = Some(vec![name.to_string()]);
    let create = namespace
        .create_table(
            CreateTableRequest {
                id: id.clone(),
                ..Default::default()
            },
            Bytes::from(create_scalar_table_ipc_data()),
        )
        .await;
    let declare = namespace
        .declare_table(DeclareTableRequest {
            id,
            ..Default::default()
        })
        .await;
    for (op, result) in [("create", create.err()), ("declare", declare.err())] {
        let err = result.unwrap_or_else(|| panic!("{op} accepted {name:?}"));
        assert_eq!(mutation_error_code(err), ErrorCode::InvalidInput, "{op}");
    }
}

#[rstest]
#[tokio::test]
async fn test_root_table_name_keeps_spaces_and_dots(
    #[values(false, true)] manifest_enabled: bool,
    #[values(false, true)] root_as_uri: bool,
    #[values("my table", "..", "v.2")] name: &str,
) {
    let temp = TempStdDir::default();
    let namespace = DirectoryNamespaceBuilder::new(root_location(&temp, root_as_uri))
        .manifest_enabled(manifest_enabled)
        .dir_listing_enabled(true)
        .build()
        .await
        .unwrap();
    create_scalar_table(&namespace, name).await;
    assert_eq!(
        open_dataset(&namespace, name)
            .await
            .count_rows(None)
            .await
            .unwrap(),
        3
    );
}

#[rstest]
#[case::default_mode(false)]
#[case::migration_mode(true)]
#[tokio::test]
async fn test_deregister_while_register_paused_after_manifest_insert(
    #[case] migration_enabled: bool,
) {
    use std::ops::Range;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    use futures::stream::BoxStream;
    use lance_io::storage::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PaginatedListOptions, PaginatedListResult, PutMultipartOptions, PutPayload, PutResult,
        RenameOptions, Result as OSResult,
    };
    use lance_namespace::models::DeregisterTableRequest;
    use tokio::sync::Notify;

    #[derive(Debug)]
    struct PauseAfterManifestCommitBackend {
        target: Arc<dyn StorageBackend>,
        armed: Arc<AtomicBool>,
        manifest_committed: Arc<Notify>,
        resume_register: Arc<Notify>,
    }

    impl PauseAfterManifestCommitBackend {
        async fn maybe_pause(&self, location: &lance_io::storage::Path) {
            let path = location.as_ref();
            if path.contains("__manifest/_versions/")
                && path.ends_with(".manifest")
                && self.armed.swap(false, Ordering::SeqCst)
            {
                self.manifest_committed.notify_one();
                self.resume_register.notified().await;
            }
        }
    }

    impl std::fmt::Display for PauseAfterManifestCommitBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "PauseAfterManifestCommitBackend({})", self.target)
        }
    }

    #[async_trait]
    impl StorageBackend for PauseAfterManifestCommitBackend {
        async fn put_opts(
            &self,
            location: &lance_io::storage::Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> OSResult<PutResult> {
            let result = self.target.put_opts(location, payload, opts).await?;
            self.maybe_pause(location).await;
            Ok(result)
        }

        async fn put_multipart_opts(
            &self,
            location: &lance_io::storage::Path,
            opts: PutMultipartOptions,
        ) -> OSResult<Box<dyn MultipartUpload>> {
            self.target.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &lance_io::storage::Path,
            options: GetOptions,
        ) -> OSResult<GetResult> {
            self.target.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &lance_io::storage::Path,
            ranges: &[Range<u64>],
        ) -> OSResult<Vec<Bytes>> {
            self.target.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, OSResult<lance_io::storage::Path>>,
        ) -> BoxStream<'static, OSResult<lance_io::storage::Path>> {
            self.target.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&lance_io::storage::Path>,
        ) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.target.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&lance_io::storage::Path>,
            offset: &lance_io::storage::Path,
        ) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.target.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&lance_io::storage::Path>,
        ) -> OSResult<ListResult> {
            self.target.list_with_delimiter(prefix).await
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> OSResult<PaginatedListResult> {
            self.target.list_paginated(prefix, options).await
        }

        async fn copy_opts(
            &self,
            from: &lance_io::storage::Path,
            to: &lance_io::storage::Path,
            opts: CopyOptions,
        ) -> OSResult<()> {
            self.target.copy_opts(from, to, opts).await?;
            self.maybe_pause(to).await;
            Ok(())
        }

        async fn rename_opts(
            &self,
            from: &lance_io::storage::Path,
            to: &lance_io::storage::Path,
            opts: RenameOptions,
        ) -> OSResult<()> {
            self.target.rename_opts(from, to, opts).await?;
            self.maybe_pause(to).await;
            Ok(())
        }
    }

    #[derive(Debug)]
    struct PauseAfterManifestCommitProvider {
        armed: Arc<AtomicBool>,
        manifest_committed: Arc<Notify>,
        resume_register: Arc<Notify>,
    }

    #[async_trait]
    impl lance_io::storage::StorageProvider for PauseAfterManifestCommitProvider {
        async fn new_backend(
            &self,
            base_path: Url,
            params: &StorageParams,
        ) -> Result<BackendConfig> {
            let mut config = FileStoreProvider.new_backend(base_path, params).await?;
            config.backend = Arc::new(PauseAfterManifestCommitBackend {
                target: config.backend,
                armed: self.armed.clone(),
                manifest_committed: self.manifest_committed.clone(),
                resume_register: self.resume_register.clone(),
            });
            Ok(config)
        }

        fn extract_path(&self, url: &Url) -> Result<lance_io::storage::Path> {
            FileStoreProvider.extract_path(url)
        }

        fn calculate_storage_prefix(
            &self,
            url: &Url,
            storage_options: Option<&HashMap<String, String>>,
        ) -> Result<String> {
            FileStoreProvider.calculate_storage_prefix(url, storage_options)
        }
    }

    let temp_dir = TempStdDir::default();
    let armed = Arc::new(AtomicBool::new(false));
    let manifest_committed = Arc::new(Notify::new());
    let resume_register = Arc::new(Notify::new());

    let registry = Arc::new(StorageRegistry::default());
    registry.insert(
        "file-pause-manifest",
        Arc::new(PauseAfterManifestCommitProvider {
            armed: armed.clone(),
            manifest_committed: manifest_committed.clone(),
            resume_register: resume_register.clone(),
        }),
    );
    let pause_session = Arc::new(lance::session::Session::new(0, 0, registry));
    let file_url = uri_to_url(temp_dir.to_str().unwrap()).unwrap();
    let mut pause_url = Url::parse("file-pause-manifest:///").unwrap();
    pause_url.set_path(file_url.path());

    let ns_register = Arc::new(
        DirectoryNamespaceBuilder::new(pause_url.to_string())
            .manifest_enabled(true)
            .dir_listing_enabled(true)
            .dir_listing_to_manifest_migration_enabled(migration_enabled)
            .session(pause_session)
            .build()
            .await
            .unwrap(),
    );
    let ns_deregister = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .manifest_enabled(true)
        .dir_listing_enabled(true)
        .dir_listing_to_manifest_migration_enabled(migration_enabled)
        .build()
        .await
        .unwrap();

    let id = Some(vec!["t1".to_string()]);
    ns_deregister
        .create_table(
            CreateTableRequest {
                id: id.clone(),
                ..Default::default()
            },
            Bytes::from(create_non_empty_test_ipc_data()),
        )
        .await
        .unwrap();
    let deregister_req = DeregisterTableRequest {
        id: id.clone(),
        ..Default::default()
    };
    ns_deregister
        .deregister_table(deregister_req.clone())
        .await
        .unwrap();
    let marker = temp_dir.join("t1.lance/.lance-deregistered");
    assert!(marker.exists());

    armed.store(true, Ordering::SeqCst);
    let register_handle = {
        let ns_register = ns_register.clone();
        let id = id.clone();
        tokio::spawn(async move {
            ns_register
                .register_table(RegisterTableRequest {
                    id,
                    ..RegisterTableRequest::new("t1.lance".to_string())
                })
                .await
                .unwrap();
        })
    };

    tokio::time::timeout(Duration::from_secs(10), manifest_committed.notified())
        .await
        .expect("register_table should commit to __manifest");

    tokio::time::timeout(
        Duration::from_secs(10),
        ns_deregister.deregister_table(deregister_req),
    )
    .await
    .expect("deregister_table should complete while register_table is paused")
    .unwrap();
    resume_register.notify_one();
    tokio::time::timeout(Duration::from_secs(10), register_handle)
        .await
        .expect("register_table should finish after resume")
        .unwrap();

    assert_eq!(
        mutation_error_code(
            ns_deregister
                .table_exists(TableExistsRequest {
                    id: id.clone(),
                    ..Default::default()
                })
                .await
                .unwrap_err()
        ),
        ErrorCode::TableNotFound
    );
    let listed = ns_deregister
        .list_tables(ListTablesRequest {
            id: Some(vec![]),
            ..Default::default()
        })
        .await
        .unwrap()
        .tables;
    assert!(!listed.contains(&"t1".to_string()), "{listed:?}");
    assert_eq!(
        mutation_error_code(
            ns_deregister
                .drop_table(DropTableRequest {
                    id,
                    ..Default::default()
                })
                .await
                .unwrap_err()
        ),
        ErrorCode::TableNotFound
    );
    let dataset = Dataset::open(temp_dir.join("t1.lance").to_str().unwrap())
        .await
        .unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
}
