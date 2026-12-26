// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::record_batch;
use arrow_array::types::{Int32Type, Int64Type};
use arrow_array::{
    ArrayRef, Decimal128Array, Int32Array, Int64Array, RecordBatch, RecordBatchIterator,
    StringArray, TimestampSecondArray,
};
use arrow_schema::Schema;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::prelude::SessionContext;
use lance::Dataset;
use lance::dataset::{WriteMode, WriteParams};
use lance_namespace::LanceNamespace;
use lance_namespace::models::{
    CreateNamespaceRequest, DeclareTableRequest, DescribeNamespaceRequest,
    DescribeNamespaceResponse, DescribeTableRequest, DescribeTableResponse, DropTableRequest,
    ListNamespacesRequest, ListNamespacesResponse, ListTablesRequest, ListTablesResponse,
    NamespaceExistsRequest, RegisterTableRequest, TableExistsRequest,
};
use lance_namespace_datafusion::{NamespaceLevel, SessionBuilder};
use lance_namespace_impls::{
    DirectoryNamespaceBuilder, RestAdapter, RestAdapterConfig, RestAdapterHandle,
    RestNamespaceBuilder,
};
use tempfile::TempDir;

struct Context {
    #[allow(dead_code)]
    root_dir: TempDir,
    #[allow(dead_code)]
    extra_dir: TempDir,
    ctx: SessionContext,
}

fn col<T: 'static>(batch: &RecordBatch, idx: usize) -> &T {
    batch.column(idx).as_any().downcast_ref::<T>().unwrap()
}

fn customers_data() -> (Arc<Schema>, RecordBatch) {
    let batch = record_batch!(
        ("customer_id", Int32, vec![1, 2, 3]),
        ("name", Utf8, vec!["Alice", "Bob", "Carol"]),
        ("city", Utf8, vec!["NY", "SF", "LA"])
    )
    .unwrap();
    let schema = batch.schema();

    (schema, batch)
}

fn orders_data() -> (Arc<Schema>, RecordBatch) {
    let batch = record_batch!(
        ("order_id", Int32, vec![101, 102, 103]),
        ("customer_id", Int32, vec![1, 2, 3]),
        ("amount", Int32, vec![100, 200, 300])
    )
    .unwrap();
    let schema = batch.schema();

    (schema, batch)
}

fn orders2_data() -> (Arc<Schema>, RecordBatch) {
    let batch = record_batch!(
        ("order_id", Int32, vec![201, 202]),
        ("customer_id", Int32, vec![1, 2]),
        ("amount", Int32, vec![150, 250])
    )
    .unwrap();
    let schema = batch.schema();

    (schema, batch)
}

fn customers_dim_data() -> (Arc<Schema>, RecordBatch) {
    let batch = record_batch!(
        ("customer_id", Int32, vec![1, 2, 3]),
        ("segment", Utf8, vec!["Silver", "Gold", "Platinum"])
    )
    .unwrap();
    let schema = batch.schema();

    (schema, batch)
}

async fn write_table(
    dir: &TempDir,
    file_name: &str,
    schema: Arc<Schema>,
    batch: RecordBatch,
) -> DFResult<()> {
    let full_path = dir.path().join(file_name);
    if let Some(parent) = full_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let uri = full_path.to_str().unwrap().to_string();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let write_params = WriteParams {
        mode: WriteMode::Create,
        ..Default::default()
    };

    Dataset::write(reader, &uri, Some(write_params))
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    Ok(())
}

async fn setup_test_context() -> DFResult<Context> {
    let root_dir = TempDir::new()?;
    let extra_dir = TempDir::new()?;

    let (customers_schema, customers_batch) = customers_data();
    write_table(
        &root_dir,
        "retail$sales$customers.lance",
        customers_schema,
        customers_batch,
    )
    .await?;

    let (orders_schema, orders_batch) = orders_data();
    write_table(
        &root_dir,
        "retail$sales$orders.lance",
        orders_schema,
        orders_batch,
    )
    .await?;

    let (orders2_schema, orders2_batch) = orders2_data();
    write_table(
        &root_dir,
        "wholesale$sales2$orders2.lance",
        orders2_schema,
        orders2_batch,
    )
    .await?;

    let (dim_schema, dim_batch) = customers_dim_data();
    write_table(
        &extra_dir,
        "crm$dim$customers_dim.lance",
        dim_schema,
        dim_batch,
    )
    .await?;

    let root_path = root_dir.path().to_string_lossy().to_string();
    let root_dir_ns = DirectoryNamespaceBuilder::new(root_path)
        .manifest_enabled(true)
        .dir_listing_enabled(true)
        .build()
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    let extra_path = extra_dir.path().to_string_lossy().to_string();
    let extra_dir_ns = DirectoryNamespaceBuilder::new(extra_path)
        .manifest_enabled(true)
        .dir_listing_enabled(true)
        .build()
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    // Create nested namespaces for retail / wholesale / crm.
    let mut create_retail = CreateNamespaceRequest::new();
    create_retail.id = Some(vec!["retail".to_string()]);
    root_dir_ns
        .create_namespace(create_retail)
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    let mut create_sales = CreateNamespaceRequest::new();
    create_sales.id = Some(vec!["retail".to_string(), "sales".to_string()]);
    root_dir_ns
        .create_namespace(create_sales)
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    let mut create_wholesale = CreateNamespaceRequest::new();
    create_wholesale.id = Some(vec!["wholesale".to_string()]);
    root_dir_ns
        .create_namespace(create_wholesale)
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    let mut create_sales2 = CreateNamespaceRequest::new();
    create_sales2.id = Some(vec!["wholesale".to_string(), "sales2".to_string()]);
    root_dir_ns
        .create_namespace(create_sales2)
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    let mut create_crm = CreateNamespaceRequest::new();
    create_crm.id = Some(vec!["crm".to_string()]);
    extra_dir_ns
        .create_namespace(create_crm)
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    let mut create_dim = CreateNamespaceRequest::new();
    create_dim.id = Some(vec!["crm".to_string(), "dim".to_string()]);
    extra_dir_ns
        .create_namespace(create_dim)
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    // Directory migration preserves `$` in root table names, so register the
    // intended namespace boundaries explicitly instead of inferring them from filenames.
    for (namespace, id, location) in [
        (
            &root_dir_ns,
            ["retail", "sales", "customers"],
            "retail$sales$customers.lance",
        ),
        (
            &root_dir_ns,
            ["retail", "sales", "orders"],
            "retail$sales$orders.lance",
        ),
        (
            &root_dir_ns,
            ["wholesale", "sales2", "orders2"],
            "wholesale$sales2$orders2.lance",
        ),
        (
            &extra_dir_ns,
            ["crm", "dim", "customers_dim"],
            "crm$dim$customers_dim.lance",
        ),
    ] {
        let mut request = RegisterTableRequest::new(location.to_string());
        request.id = Some(id.into_iter().map(str::to_string).collect());
        namespace
            .register_table(request)
            .await
            .map_err(|e| DataFusionError::Execution(e.to_string()))?;
    }

    let root_ns: Arc<dyn LanceNamespace> = Arc::new(root_dir_ns);
    let extra_ns: Arc<dyn LanceNamespace> = Arc::new(extra_dir_ns);

    let ctx = SessionBuilder::new()
        .with_root(NamespaceLevel::from_root(Arc::clone(&root_ns)))
        .add_catalog(
            "crm",
            NamespaceLevel::from_namespace(Arc::clone(&extra_ns), vec!["crm".to_string()]),
        )
        .build()
        .await?;

    Ok(Context {
        root_dir,
        extra_dir,
        ctx,
    })
}

#[tokio::test]
async fn join_within_retail() -> DFResult<()> {
    let ns = setup_test_context().await?;

    let df = ns
        .ctx
        .sql(
            "SELECT customers.name, orders.amount \
             FROM retail.sales.customers customers \
             JOIN retail.sales.orders orders \
               ON customers.customer_id = orders.customer_id \
             WHERE customers.customer_id = 2",
        )
        .await?;
    let batches = df.collect().await?;
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    assert_eq!(batch.num_rows(), 1);

    let name_col = col::<StringArray>(batch, 0);
    let amount_col = col::<Int32Array>(batch, 1);

    assert_eq!(name_col.value(0), "Bob");
    assert_eq!(amount_col.value(0), 200);

    Ok(())
}

#[tokio::test]
async fn join_across_root_catalogs() -> DFResult<()> {
    let ns = setup_test_context().await?;

    let df = ns
        .ctx
        .sql(
            "SELECT c.name, o2.amount \
             FROM retail.sales.customers c \
             JOIN wholesale.sales2.orders2 o2 \
               ON c.customer_id = o2.customer_id \
             WHERE o2.order_id = 202",
        )
        .await?;
    let batches = df.collect().await?;
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    assert_eq!(batch.num_rows(), 1);

    let name_col = col::<StringArray>(batch, 0);
    let amount_col = col::<Int32Array>(batch, 1);

    assert_eq!(name_col.value(0), "Bob");
    assert_eq!(amount_col.value(0), 250);

    Ok(())
}

#[tokio::test]
async fn join_across_catalogs() -> DFResult<()> {
    let ns = setup_test_context().await?;

    let df = ns
        .ctx
        .sql(
            "SELECT customers.name, dim.segment \
             FROM retail.sales.customers customers \
             JOIN crm.dim.customers_dim dim \
               ON customers.customer_id = dim.customer_id \
             WHERE customers.customer_id = 3",
        )
        .await?;
    let batches = df.collect().await?;
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    assert_eq!(batch.num_rows(), 1);

    let name_col = col::<StringArray>(batch, 0);
    let segment_col = col::<StringArray>(batch, 1);

    assert_eq!(name_col.value(0), "Carol");
    assert_eq!(segment_col.value(0), "Platinum");

    Ok(())
}

#[tokio::test]
async fn aggregation_city_totals() -> DFResult<()> {
    let ns = setup_test_context().await?;

    let df = ns
        .ctx
        .sql(
            "SELECT city, SUM(amount) AS total \
             FROM retail.sales.orders o \
             JOIN retail.sales.customers c \
               ON c.customer_id = o.customer_id \
             GROUP BY city \
             ORDER BY city",
        )
        .await?;
    let batches = df.collect().await?;
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    assert_eq!(batch.num_rows(), 3);

    let city_col = col::<StringArray>(batch, 0);
    let total_col = col::<Int64Array>(batch, 1);

    assert_eq!(city_col.value(0), "LA");
    assert_eq!(total_col.value(0), 300);

    assert_eq!(city_col.value(1), "NY");
    assert_eq!(total_col.value(1), 100);

    assert_eq!(city_col.value(2), "SF");
    assert_eq!(total_col.value(2), 200);

    Ok(())
}

#[tokio::test]
async fn cte_view_customer_orders() -> DFResult<()> {
    let ns = setup_test_context().await?;

    let df = ns
        .ctx
        .sql(
            "WITH customer_orders AS ( \
                 SELECT c.customer_id, c.name, o.order_id, o.amount \
                 FROM retail.sales.customers c \
                 JOIN retail.sales.orders o \
                   ON c.customer_id = o.customer_id \
             ) \
             SELECT order_id, name, amount FROM customer_orders WHERE customer_id = 1",
        )
        .await?;
    let batches = df.collect().await?;
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    assert_eq!(batch.num_rows(), 1);

    let order_id_col = col::<Int32Array>(batch, 0);
    let name_col = col::<StringArray>(batch, 1);
    let amount_col = col::<Int32Array>(batch, 2);

    assert_eq!(order_id_col.value(0), 101);
    assert_eq!(name_col.value(0), "Alice");
    assert_eq!(amount_col.value(0), 100);

    Ok(())
}

/// A cached table that fell behind the committed version is replaced on the
/// next lookup. The lookup runs on its own thread because the deadlock this
/// guards against would otherwise never return.
#[tokio::test]
async fn stale_table_is_reloaded_without_deadlocking() -> DFResult<()> {
    use std::time::Duration;

    use datafusion::catalog::SchemaProvider;
    use datafusion::datasource::TableProvider;
    use lance::datafusion::LanceTableProvider;
    use lance_namespace_datafusion::LanceSchemaProvider;

    let dir = TempDir::new()?;
    let (schema, batch) = customers_data();
    let location = "retail$sales$customers.lance";
    write_table(&dir, location, schema.clone(), batch.clone()).await?;

    let root_path = dir.path().to_string_lossy().to_string();
    let namespace = DirectoryNamespaceBuilder::new(root_path)
        .manifest_enabled(true)
        .dir_listing_enabled(true)
        .build()
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;
    for id in [vec!["retail"], vec!["retail", "sales"]] {
        let mut request = CreateNamespaceRequest::new();
        request.id = Some(id.into_iter().map(str::to_string).collect());
        namespace
            .create_namespace(request)
            .await
            .map_err(|e| DataFusionError::Execution(e.to_string()))?;
    }
    let mut request = RegisterTableRequest::new(location.to_string());
    request.id = Some(vec![
        "retail".to_string(),
        "sales".to_string(),
        "customers".to_string(),
    ]);
    namespace
        .register_table(request)
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    let level = NamespaceLevel::from_namespace(
        Arc::new(namespace) as Arc<dyn LanceNamespace>,
        vec!["retail".to_string(), "sales".to_string()],
    );
    let provider = Arc::new(LanceSchemaProvider::try_new(level).await?);
    let version_of = |table: &Arc<dyn TableProvider>| {
        table
            .downcast_ref::<LanceTableProvider>()
            .unwrap()
            .dataset()
            .version()
            .version
    };
    let first = provider.table("customers").await?.unwrap();
    let first_version = version_of(&first);

    // Another writer commits a new version.
    let uri = dir.path().join(location).to_string_lossy().to_string();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    Dataset::open(&uri)
        .await?
        .append(reader, None)
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    let (tx, rx) = std::sync::mpsc::channel();
    let lookup = {
        let provider = Arc::clone(&provider);
        std::thread::spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async {
                    tx.send(provider.table("customers").await).ok();
                })
        })
    };
    let reloaded = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("looking up a stale table must not deadlock")?
        .unwrap();
    assert!(version_of(&reloaded) > first_version);
    lookup.join().unwrap();
    Ok(())
}

/// A session that already queried a table must follow its name when the table is
/// dropped and recreated, even though the new table has the old version number.
async fn check_recreated_table(schema_id: Vec<String>) -> DFResult<()> {
    use lance_namespace_datafusion::LanceSchemaProvider;

    let dir = TempDir::new()?;
    let namespace: Arc<dyn LanceNamespace> = Arc::new(
        DirectoryNamespaceBuilder::new(dir.path().to_string_lossy().to_string())
            .build()
            .await?,
    );
    if !schema_id.is_empty() {
        let mut request = CreateNamespaceRequest::new();
        request.id = Some(schema_id.clone());
        namespace.create_namespace(request).await?;
    }
    let mut table_id = schema_id.clone();
    table_id.push("customers".to_string());
    let create = async |batch: RecordBatch| {
        let schema = batch.schema();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        Dataset::write_into_namespace(reader, namespace.clone(), table_id.clone(), None).await
    };
    let drop_table = async || {
        let mut request = DropTableRequest::new();
        request.id = Some(table_id.clone());
        namespace.drop_table(request).await
    };

    let old = create(record_batch!(("a", Int32, vec![1, 2, 3])).unwrap()).await?;
    let level = NamespaceLevel::from_namespace(namespace.clone(), schema_id);
    let provider = LanceSchemaProvider::try_new(level).await?;
    let ctx = SessionContext::new();
    ctx.catalog("datafusion")
        .unwrap()
        .register_schema("lance", Arc::new(provider))?;
    let count = async || -> DFResult<i64> {
        let query = ctx.sql("SELECT count(*) FROM lance.customers").await?;
        let batches = query.collect().await?;
        Ok(col::<Int64Array>(&batches[0], 0).value(0))
    };
    assert_eq!(count().await?, 3);

    drop_table().await?;
    let new = create(record_batch!(("a", Int32, vec![7, 8])).unwrap()).await?;
    assert_eq!(new.version().version, old.version().version);
    assert_eq!(count().await?, 2);
    let batches = ctx
        .sql("SELECT a FROM lance.customers ORDER BY a")
        .await?
        .collect()
        .await?;
    assert_eq!(col::<Int32Array>(&batches[0], 0).values(), &[7, 8]);

    // A dropped table is a missing table.
    drop_table().await?;
    let error = count().await.unwrap_err().to_string();
    assert!(
        error.contains("customers") && error.contains("not found"),
        "{error}"
    );
    Ok(())
}

/// The new table is at the location of the old one.
#[tokio::test]
async fn recreated_root_table_is_read_again() -> DFResult<()> {
    check_recreated_table(vec![]).await
}

/// The new table is at another location.
#[tokio::test]
async fn recreated_child_table_is_read_again() -> DFResult<()> {
    check_recreated_table(vec!["sales".to_string()]).await
}

/// A name with no table in the default Lance schema resolves to no table
/// rather than an error, so the query can still use table functions and gets
/// DataFusion's own error for a missing table.
#[tokio::test]
async fn missing_table_in_default_schema_is_not_an_error() -> DFResult<()> {
    use datafusion::catalog::SchemaProvider;
    use lance_namespace_datafusion::LanceSchemaProvider;

    let ns = setup_test_context().await?;
    let root: Arc<dyn LanceNamespace> = Arc::new(
        DirectoryNamespaceBuilder::new(ns.root_dir.path().to_string_lossy().to_string())
            .manifest_enabled(true)
            .dir_listing_enabled(true)
            .build()
            .await
            .map_err(|e| DataFusionError::Execution(e.to_string()))?,
    );

    let schema = LanceSchemaProvider::try_new(NamespaceLevel::from_namespace(
        Arc::clone(&root),
        vec!["retail".to_string(), "sales".to_string()],
    ))
    .await?;
    assert!(schema.table("no_such_table").await?.is_none());
    assert!(schema.table("customers").await?.is_some());

    let ctx = SessionBuilder::new()
        .with_root(NamespaceLevel::from_root(root))
        .with_default_catalog("retail", None)
        .with_default_schema("sales", None)
        .build()
        .await?;
    let batches = ctx
        .sql("SELECT count(*) FROM generate_series(1, 3)")
        .await?
        .collect()
        .await?;
    assert_eq!(col::<Int64Array>(&batches[0], 0).value(0), 3);

    let error = ctx
        .sql("SELECT * FROM no_such_table")
        .await
        .expect_err("a missing table must fail to plan");
    assert!(
        error.to_string().contains("no_such_table") && error.to_string().contains("not found"),
        "{error}"
    );
    Ok(())
}

/// Tables a schema has not loaded yet are still listed, so `SHOW TABLES` and
/// `information_schema.tables` see every table of the namespace.
#[tokio::test]
async fn information_schema_lists_unqueried_tables() -> DFResult<()> {
    use datafusion::prelude::SessionConfig;

    let ns = setup_test_context().await?;
    let root: Arc<dyn LanceNamespace> = Arc::new(
        DirectoryNamespaceBuilder::new(ns.root_dir.path().to_string_lossy().to_string())
            .manifest_enabled(true)
            .dir_listing_enabled(true)
            .build()
            .await
            .map_err(|e| DataFusionError::Execution(e.to_string()))?,
    );
    let ctx = SessionBuilder::new()
        .with_root(NamespaceLevel::from_root(root))
        .with_config(SessionConfig::new().with_information_schema(true))
        .build()
        .await?;

    let batches = ctx
        .sql(
            "SELECT table_catalog, table_schema, table_name FROM information_schema.tables \
             WHERE table_schema <> 'information_schema' \
             ORDER BY table_catalog, table_schema, table_name",
        )
        .await?
        .collect()
        .await?;
    let mut tables = Vec::new();
    for batch in &batches {
        for row in 0..batch.num_rows() {
            tables.push(
                (0..3)
                    .map(|i| col::<StringArray>(batch, i).value(row).to_string())
                    .collect::<Vec<_>>()
                    .join("."),
            );
        }
    }
    assert_eq!(
        tables,
        vec![
            "retail.sales.customers",
            "retail.sales.orders",
            "wholesale.sales2.orders2",
        ]
    );

    let schema = ctx.catalog("retail").unwrap().schema("sales").unwrap();
    assert!(schema.table_exist("orders"));
    assert!(!schema.table_exist("no_such_table"));
    Ok(())
}

/// A declared table has no schema until its first write. It must not make
/// `information_schema` fail for the other tables of the session.
#[tokio::test]
async fn information_schema_skips_declared_table_until_written() -> DFResult<()> {
    use datafusion::prelude::SessionConfig;
    use lance_namespace_datafusion::LanceSchemaProvider;

    let dir = TempDir::new()?;
    let namespace: Arc<dyn LanceNamespace> = Arc::new(
        DirectoryNamespaceBuilder::new(dir.path().to_string_lossy().to_string())
            .build()
            .await?,
    );
    let data = || {
        let batch = record_batch!(("a", Int32, vec![1, 2, 3])).unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };

    let table_id = vec!["written".to_string()];
    Dataset::write_into_namespace(data(), namespace.clone(), table_id, None).await?;
    let mut request = DeclareTableRequest::new();
    request.id = Some(vec!["declared".to_string()]);
    let declared = namespace.declare_table(request).await?;

    let level = NamespaceLevel::from_namespace(namespace, vec![]);
    let provider = LanceSchemaProvider::try_new(level).await?;
    let ctx = SessionContext::new_with_config(SessionConfig::new().with_information_schema(true));
    ctx.catalog("datafusion")
        .unwrap()
        .register_schema("lance", Arc::new(provider))?;
    let listed = async |view: &str| -> DFResult<Vec<String>> {
        let query = format!(
            "SELECT table_name FROM information_schema.{view} \
             WHERE table_schema = 'lance' ORDER BY table_name"
        );
        let batches = ctx.sql(&query).await?.collect().await?;
        Ok(batches
            .iter()
            .flat_map(|batch| col::<StringArray>(batch, 0).iter().flatten())
            .map(String::from)
            .collect())
    };

    assert_eq!(listed("tables").await?, vec!["written"]);
    assert_eq!(listed("columns").await?, vec!["written"]);
    let error = ctx
        .sql("SELECT * FROM lance.declared")
        .await
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("declared") && error.contains("not found"),
        "{error}"
    );

    // The first write makes it a table like any other.
    Dataset::write(data(), declared.location.unwrap().as_str(), None).await?;
    assert_eq!(listed("tables").await?, vec!["declared", "written"]);
    assert_eq!(listed("columns").await?, vec!["declared", "written"]);
    Ok(())
}

/// A namespace that reads tables by name, and answers a request to list
/// tables with `error`.
#[derive(Debug)]
struct ListTablesFails {
    inner: Arc<dyn LanceNamespace>,
    error: fn() -> lance::Error,
}

/// The error the trait's default `list_tables` returns.
fn list_tables_not_supported() -> lance::Error {
    lance::Error::not_supported("list_tables not implemented")
}

fn list_tables_broken() -> lance::Error {
    lance::Error::io("table listing is broken")
}

#[async_trait::async_trait]
impl LanceNamespace for ListTablesFails {
    async fn list_namespaces(
        &self,
        request: ListNamespacesRequest,
    ) -> lance::Result<ListNamespacesResponse> {
        self.inner.list_namespaces(request).await
    }

    async fn describe_namespace(
        &self,
        request: DescribeNamespaceRequest,
    ) -> lance::Result<DescribeNamespaceResponse> {
        self.inner.describe_namespace(request).await
    }

    async fn namespace_exists(&self, request: NamespaceExistsRequest) -> lance::Result<()> {
        self.inner.namespace_exists(request).await
    }

    async fn list_tables(&self, _request: ListTablesRequest) -> lance::Result<ListTablesResponse> {
        Err((self.error)())
    }

    async fn describe_table(
        &self,
        request: DescribeTableRequest,
    ) -> lance::Result<DescribeTableResponse> {
        self.inner.describe_table(request).await
    }

    async fn table_exists(&self, request: TableExistsRequest) -> lance::Result<()> {
        self.inner.table_exists(request).await
    }

    fn namespace_id(&self) -> String {
        format!("list-tables-fails({})", self.inner.namespace_id())
    }
}

/// The test tables' namespace, whose `list_tables` fails with `error`.
async fn list_tables_fails(
    ns: &Context,
    error: fn() -> lance::Error,
) -> DFResult<Arc<dyn LanceNamespace>> {
    let inner: Arc<dyn LanceNamespace> = Arc::new(
        DirectoryNamespaceBuilder::new(ns.root_dir.path().to_string_lossy().to_string())
            .manifest_enabled(true)
            .dir_listing_enabled(true)
            .build()
            .await
            .map_err(|e| DataFusionError::Execution(e.to_string()))?,
    );
    Ok(Arc::new(ListTablesFails { inner, error }))
}

/// Serves `backend` through the REST adapter, and returns the server and a
/// REST client of it.
async fn over_rest(
    backend: Arc<dyn LanceNamespace>,
) -> DFResult<(RestAdapterHandle, Arc<dyn LanceNamespace>)> {
    let config = RestAdapterConfig {
        port: 0,
        ..Default::default()
    };
    let server = RestAdapter::new(backend, config)
        .start()
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;
    let client = RestNamespaceBuilder::new(format!("http://127.0.0.1:{}", server.port())).build();
    Ok((server, Arc::new(client)))
}

/// Listing tables is optional: a namespace without it still builds its
/// catalogs, and its tables are still read by name, directly or through the
/// REST adapter.
#[tokio::test(flavor = "multi_thread")]
async fn namespace_without_list_tables_reads_tables_by_name() -> DFResult<()> {
    let ns = setup_test_context().await?;
    let direct = list_tables_fails(&ns, list_tables_not_supported).await?;
    let (server, rest) = over_rest(Arc::clone(&direct)).await?;

    for root in [direct, rest] {
        let ctx = SessionBuilder::new()
            .with_root(NamespaceLevel::from_root(root))
            .build()
            .await?;

        let schema = ctx.catalog("retail").unwrap().schema("sales").unwrap();
        assert!(schema.table_names().is_empty());

        let batches = ctx
            .sql("SELECT count(*) FROM retail.sales.orders")
            .await?
            .collect()
            .await?;
        assert_eq!(col::<Int64Array>(&batches[0], 0).value(0), 3);
        assert_eq!(schema.table_names(), vec!["orders".to_string()]);
        assert!(schema.table_exist("orders"));
    }
    server.shutdown();
    Ok(())
}

/// Any other failure to list tables still fails building the catalogs,
/// directly or through the REST adapter.
#[tokio::test(flavor = "multi_thread")]
async fn failure_to_list_tables_is_an_error() -> DFResult<()> {
    let ns = setup_test_context().await?;
    let direct = list_tables_fails(&ns, list_tables_broken).await?;
    let (server, rest) = over_rest(Arc::clone(&direct)).await?;

    for root in [direct, rest] {
        let error = SessionBuilder::new()
            .with_root(NamespaceLevel::from_root(root))
            .build()
            .await
            .err()
            .expect("listing tables failed");
        assert!(
            error.to_string().contains("table listing is broken"),
            "{error}"
        );
    }
    server.shutdown();
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn namespace_sql_preserves_finer_unit_timestamps_casts_and_in_lists() -> DFResult<()> {
    let root_dir = TempDir::new()?;
    let d = Decimal128Array::from(vec![Some(0), Some(100), Some(150), Some(199), Some(200)])
        .with_precision_and_scale(10, 2)?;
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])) as ArrayRef,
        ),
        (
            "ts",
            Arc::new(TimestampSecondArray::from(vec![0, 1, 2, 3, 4])),
        ),
        ("d", Arc::new(d)),
        (
            "big",
            Arc::new(Int64Array::from(vec![
                Some(0),
                Some(5),
                Some(1_i64 << 40),
                Some(7),
                None,
            ])),
        ),
        (
            "x",
            Arc::new(Int32Array::from(vec![
                Some(1),
                Some(3),
                Some(5),
                None,
                Some(2),
            ])),
        ),
    ])?;
    let schema = batch.schema();
    write_table(&root_dir, "retail$sales$events.lance", schema, batch).await?;

    let root_path = root_dir.path().to_string_lossy().to_string();
    let root_dir_ns = DirectoryNamespaceBuilder::new(root_path)
        .manifest_enabled(true)
        .dir_listing_enabled(true)
        .build()
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    for id in [vec!["retail"], vec!["retail", "sales"]] {
        let mut req = CreateNamespaceRequest::new();
        req.id = Some(id.into_iter().map(str::to_string).collect());
        root_dir_ns
            .create_namespace(req)
            .await
            .map_err(|e| DataFusionError::Execution(e.to_string()))?;
    }

    let mut reg = RegisterTableRequest::new("retail$sales$events.lance".to_string());
    reg.id = Some(vec![
        "retail".to_string(),
        "sales".to_string(),
        "events".to_string(),
    ]);
    root_dir_ns
        .register_table(reg)
        .await
        .map_err(|e| DataFusionError::Execution(e.to_string()))?;

    let ctx = SessionBuilder::new()
        .with_root(NamespaceLevel::from_root(Arc::new(root_dir_ns)))
        .build()
        .await?;

    let ids = |batches: &[RecordBatch]| -> Vec<i32> {
        batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<Int32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect()
    };

    let ts_eq = ctx
        .sql("SELECT id FROM retail.sales.events WHERE ts = TIMESTAMP '1970-01-01 00:00:01.5'")
        .await?
        .collect()
        .await?;
    assert!(ids(&ts_eq).is_empty(), "got {:?}", ids(&ts_eq));

    let ts_having = ctx
        .sql(
            "SELECT id FROM retail.sales.events \
             GROUP BY id, ts HAVING ts = TIMESTAMP '1970-01-01 00:00:01.5'",
        )
        .await?
        .collect()
        .await?;
    assert!(ids(&ts_having).is_empty(), "got {:?}", ids(&ts_having));

    let ts_lt = ctx
        .sql(
            "SELECT COUNT(*) FROM retail.sales.events WHERE ts < TIMESTAMP '1970-01-01 00:00:01.5'",
        )
        .await?
        .collect()
        .await?;
    let count = ts_lt[0].column(0).as_primitive::<Int64Type>().value(0);
    assert_eq!(count, 2);

    let cast_eq = ctx
        .sql("SELECT id FROM retail.sales.events WHERE CAST(d AS INT) = 1 ORDER BY id")
        .await?
        .collect()
        .await?;
    assert_eq!(ids(&cast_eq), vec![1, 2, 3]);

    let try_cast_ne = ctx
        .sql("SELECT id FROM retail.sales.events WHERE TRY_CAST(big AS INT) != 5 ORDER BY id")
        .await?
        .collect()
        .await?;
    assert_eq!(ids(&try_cast_ne), vec![0, 3]);

    let combined_not_in = ctx
        .sql(
            "SELECT id FROM retail.sales.events \
             WHERE x NOT IN (1, 2) OR x NOT IN (3, 4) ORDER BY id",
        )
        .await?
        .collect()
        .await?;
    assert_eq!(ids(&combined_not_in), vec![0, 1, 2, 4]);

    let plan = ctx
        .sql("SELECT SUM(big + 1), SUM(big + 2) FROM retail.sales.events")
        .await?
        .into_optimized_plan()?
        .display_indent()
        .to_string();
    assert!(plan.contains("count("), "{plan}");

    Ok(())
}
