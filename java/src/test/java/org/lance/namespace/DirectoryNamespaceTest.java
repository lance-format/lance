/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.lance.namespace;

import org.lance.CommitBuilder;
import org.lance.Dataset;
import org.lance.Fragment;
import org.lance.FragmentMetadata;
import org.lance.FragmentOperation;
import org.lance.ReadOptions;
import org.lance.Ref;
import org.lance.Session;
import org.lance.Transaction;
import org.lance.WriteParams;
import org.lance.expire.ExpireVersionsPolicy;
import org.lance.namespace.errors.ErrorCode;
import org.lance.namespace.errors.InvalidInputException;
import org.lance.namespace.errors.LanceNamespaceException;
import org.lance.namespace.model.CountTableRowsRequest;
import org.lance.namespace.model.CreateNamespaceRequest;
import org.lance.namespace.model.CreateNamespaceResponse;
import org.lance.namespace.model.CreateTableIndexRequest;
import org.lance.namespace.model.CreateTableIndexResponse;
import org.lance.namespace.model.CreateTableRequest;
import org.lance.namespace.model.CreateTableResponse;
import org.lance.namespace.model.DeclareTableRequest;
import org.lance.namespace.model.DeclareTableResponse;
import org.lance.namespace.model.DeregisterTableRequest;
import org.lance.namespace.model.DeregisterTableResponse;
import org.lance.namespace.model.DescribeNamespaceRequest;
import org.lance.namespace.model.DescribeNamespaceResponse;
import org.lance.namespace.model.DescribeTableIndexStatsRequest;
import org.lance.namespace.model.DescribeTableIndexStatsResponse;
import org.lance.namespace.model.DescribeTableRequest;
import org.lance.namespace.model.DescribeTableResponse;
import org.lance.namespace.model.DescribeTableVersionRequest;
import org.lance.namespace.model.DescribeTableVersionResponse;
import org.lance.namespace.model.DropNamespaceRequest;
import org.lance.namespace.model.DropNamespaceResponse;
import org.lance.namespace.model.DropTableIndexRequest;
import org.lance.namespace.model.DropTableIndexResponse;
import org.lance.namespace.model.DropTableRequest;
import org.lance.namespace.model.DropTableResponse;
import org.lance.namespace.model.InsertIntoTableRequest;
import org.lance.namespace.model.InsertIntoTableResponse;
import org.lance.namespace.model.ListNamespacesRequest;
import org.lance.namespace.model.ListNamespacesResponse;
import org.lance.namespace.model.ListTableIndicesRequest;
import org.lance.namespace.model.ListTableIndicesResponse;
import org.lance.namespace.model.ListTableVersionsRequest;
import org.lance.namespace.model.ListTableVersionsResponse;
import org.lance.namespace.model.ListTablesRequest;
import org.lance.namespace.model.ListTablesResponse;
import org.lance.namespace.model.MergeInsertIntoTableRequest;
import org.lance.namespace.model.MergeInsertIntoTableResponse;
import org.lance.namespace.model.NamespaceExistsRequest;
import org.lance.namespace.model.QueryTableRequest;
import org.lance.namespace.model.QueryTableRequestVector;
import org.lance.namespace.model.RegisterTableRequest;
import org.lance.namespace.model.RegisterTableResponse;
import org.lance.namespace.model.TableExistsRequest;
import org.lance.operation.Append;
import org.lance.schema.SqlExpressions;

import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.DecimalVector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.complex.StructVector;
import org.apache.arrow.vector.ipc.ArrowFileReader;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.apache.arrow.vector.util.ByteArrayReadableSeekableByteChannel;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.math.BigDecimal;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.Callable;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/** Tests for DirectoryNamespace implementation. */
public class DirectoryNamespaceTest {
  @TempDir Path tempDir;

  protected BufferAllocator allocator;
  protected LanceNamespace namespaceClient;
  protected DirectoryNamespace innerNamespaceClient;

  @BeforeEach
  void setUp() {
    allocator = new RootAllocator(Long.MAX_VALUE);
    innerNamespaceClient = new DirectoryNamespace();

    Map<String, String> config = new HashMap<>();
    config.put("root", tempDir.toString());
    innerNamespaceClient.initialize(config, allocator);
    namespaceClient = wrapNamespace(innerNamespaceClient);
  }

  /**
   * Factory method to wrap the DirectoryNamespace. Subclasses can override this to provide a custom
   * namespace implementation.
   *
   * @param inner The DirectoryNamespace to wrap
   * @return The namespace client to use in tests (may be the same as inner or a wrapper)
   */
  protected LanceNamespace wrapNamespace(DirectoryNamespace inner) {
    return inner;
  }

  @AfterEach
  void tearDown() {
    if (namespaceClient != null && namespaceClient instanceof java.io.Closeable) {
      try {
        ((java.io.Closeable) namespaceClient).close();
      } catch (Exception e) {
        // Ignore
      }
    }
    if (allocator != null) {
      allocator.close();
    }
  }

  protected byte[] createTestTableData() throws Exception {
    Schema schema =
        new Schema(
            Arrays.asList(
                new Field("id", FieldType.nullable(new ArrowType.Int(32, true)), null),
                new Field("name", FieldType.nullable(new ArrowType.Utf8()), null),
                new Field("age", FieldType.nullable(new ArrowType.Int(32, true)), null)));

    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      IntVector idVector = (IntVector) root.getVector("id");
      VarCharVector nameVector = (VarCharVector) root.getVector("name");
      IntVector ageVector = (IntVector) root.getVector("age");

      // Allocate space for 3 rows
      idVector.allocateNew(3);
      nameVector.allocateNew(3);
      ageVector.allocateNew(3);

      idVector.set(0, 1);
      nameVector.set(0, "Alice".getBytes());
      ageVector.set(0, 30);

      idVector.set(1, 2);
      nameVector.set(1, "Bob".getBytes());
      ageVector.set(1, 25);

      idVector.set(2, 3);
      nameVector.set(2, "Charlie".getBytes());
      ageVector.set(2, 35);

      // Set value counts
      idVector.setValueCount(3);
      nameVector.setValueCount(3);
      ageVector.setValueCount(3);
      root.setRowCount(3);

      ByteArrayOutputStream out = new ByteArrayOutputStream();
      try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
        writer.writeBatch();
      }
      return out.toByteArray();
    }
  }

  @Test
  void testNamespaceId() {
    String namespaceId = namespaceClient.namespaceId();
    assertNotNull(namespaceId);
    assertTrue(
        namespaceId.contains("DirectoryNamespace"),
        "namespaceId should contain 'DirectoryNamespace', got: " + namespaceId);
  }

  @Test
  void testOpenSpecificVersionDoesNotPassVersionToDescribeTable() throws Exception {
    VersionRejectingNamespace versionRejectingNamespace =
        new VersionRejectingNamespace(innerNamespaceClient);
    namespaceClient = versionRejectingNamespace;
    List<String> tableId = Arrays.asList("test_table");

    namespaceClient.createTable(new CreateTableRequest().id(tableId), createTestTableData());
    namespaceClient.insertIntoTable(
        new InsertIntoTableRequest().id(tableId).mode("append"), createTestTableData());

    try (Dataset versionOne =
        Dataset.open()
            .allocator(allocator)
            .namespaceClient(namespaceClient)
            .tableId(tableId)
            .readOptions(new ReadOptions.Builder().setVersion(1L).build())
            .build()) {
      assertEquals(1, versionOne.version());
      assertEquals(3, versionOne.countRows());
    }

    assertTrue(
        versionRejectingNamespace.getDescribeTableCallCount() > 0,
        "Expected describeTable to be called when opening through namespace");
  }

  @Test
  void testReadsProceedWhileStorageOptionsRefreshIsInFlight() throws Exception {
    // Vended storage options expire 1 ms after they are issued, so every
    // getLatestStorageOptions() call refreshes them through describeTable.
    DirectoryNamespace vendingNamespace = new DirectoryNamespace();
    Map<String, String> config = new HashMap<>();
    config.put("root", tempDir.resolve("vending").toString());
    config.put("storage.refresh_offset_millis", "1000");
    config.put("vend_input_storage_options", "true");
    config.put("vend_input_storage_options_refresh_interval_millis", "1");
    vendingNamespace.initialize(config, allocator);
    BlockingDescribeNamespace blockingNamespace = new BlockingDescribeNamespace(vendingNamespace);
    List<String> tableId = Arrays.asList("refresh_in_flight");
    blockingNamespace.createTable(new CreateTableRequest().id(tableId), createTestTableData());

    ExecutorService executor = Executors.newCachedThreadPool();
    try (Dataset dataset =
        Dataset.open()
            .allocator(allocator)
            .namespaceClient(blockingNamespace)
            .tableId(tableId)
            .build()) {
      dataset.tags().create("v1", 1);
      // Exercise representative reads affected by the clone-before-I/O change. Their
      // progress while the refresh is parked shows that they do not wait for it; it does
      // not prove that every read entry point releases the native field guard.
      Map<String, Callable<Object>> reads = new LinkedHashMap<>();
      reads.put("countRows", dataset::countRows);
      reads.put("take", () -> countBatchRows(dataset.take(Arrays.asList(0L), Arrays.asList("id"))));
      reads.put(
          "takeRows",
          () -> countBatchRows(dataset.takeRows(Arrays.asList(0L), Arrays.asList("id"))));
      reads.put("sample", () -> countBatchRows(dataset.sample(1, Arrays.asList("id"))));
      reads.put("getVersionCount", dataset::getVersionCount);
      reads.put("latestVersion", dataset::latestVersion);
      reads.put("listVersions", dataset::listVersions);
      reads.put("calculateDataSize", dataset::calculateDataSize);
      reads.put("listIndexes", dataset::listIndexes);
      reads.put("getIndexes", dataset::getIndexes);
      reads.put("describeIndices", dataset::describeIndices);
      reads.put("getTableMetadata", dataset::getTableMetadata);
      reads.put(
          "explainExpireVersions",
          () ->
              dataset.explainExpireVersions(
                  ExpireVersionsPolicy.builder().withBeforeVersion(1).build()));
      reads.put("tags.list", () -> dataset.tags().list());
      reads.put("tags.getVersion", () -> dataset.tags().getVersion("v1"));
      reads.put("branches.list", () -> dataset.branches().list());
      reads.put("Fragment.countRows", () -> dataset.getFragments().get(0).countRows());

      blockingNamespace.blockNextDescribe();
      Future<Map<String, String>> refresh = executor.submit(dataset::getLatestStorageOptions);
      try {
        assertTrue(
            blockingNamespace.awaitBlocked(10, TimeUnit.SECONDS),
            "Expected the storage options refresh to call describeTable");
        // The refresh is parked inside native code. Reads on the same Dataset must not
        // wait for it.
        Map<String, Future<Object>> inFlight = new LinkedHashMap<>();
        reads.forEach((name, read) -> inFlight.put(name, executor.submit(read)));
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
        List<String> waited = new ArrayList<>();
        for (Map.Entry<String, Future<Object>> entry : inFlight.entrySet()) {
          try {
            entry.getValue().get(Math.max(0, deadline - System.nanoTime()), TimeUnit.NANOSECONDS);
          } catch (TimeoutException e) {
            waited.add(entry.getKey());
          }
        }
        assertEquals(
            Collections.emptyList(), waited, "Reads waited for the in-flight refresh: " + waited);
      } finally {
        blockingNamespace.release();
      }
      refresh.get(10, TimeUnit.SECONDS);
    } finally {
      executor.shutdownNow();
    }
  }

  private static long countBatchRows(ArrowReader reader) throws IOException {
    try (ArrowReader batches = reader) {
      long rows = 0;
      while (batches.loadNextBatch()) {
        rows += batches.getVectorSchemaRoot().getRowCount();
      }
      return rows;
    }
  }

  @Test
  void testRepeatedOpensShareReadOptionsSession() throws Exception {
    List<String> tableId = Arrays.asList("shared_session");
    namespaceClient.createTable(new CreateTableRequest().id(tableId), createTestTableData());

    try (Session session = Session.builder().build()) {
      ReadOptions options = new ReadOptions.Builder().setSession(session).build();
      long previousHits = 0;
      for (int i = 0; i < 2; i++) {
        try (Dataset dataset =
            Dataset.open()
                .allocator(allocator)
                .namespaceClient(namespaceClient)
                .tableId(tableId)
                .readOptions(options)
                .build()) {
          assertTrue(dataset.session().isSameAs(session));
          assertEquals(3, dataset.countRows());
        }
        assertFalse(session.isClosed());
        long hits = session.metadataCacheStats().getHits();
        if (i > 0) {
          assertTrue(hits > previousHits, "Repeated opens should reuse the metadata cache");
        }
        previousHits = hits;
      }
    }
  }

  @Test
  void testCreateAndListNamespaces() {
    // Create a namespace
    CreateNamespaceRequest createReq = new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    CreateNamespaceResponse createResp = namespaceClient.createNamespace(createReq);
    assertNotNull(createResp);

    // List namespaces
    ListNamespacesRequest listReq = new ListNamespacesRequest();
    ListNamespacesResponse listResp = namespaceClient.listNamespaces(listReq);
    assertNotNull(listResp);
    assertNotNull(listResp.getNamespaces());
    assertTrue(listResp.getNamespaces().contains("workspace"));
  }

  @Test
  void testDescribeNamespace() {
    // Create a namespace
    CreateNamespaceRequest createReq = new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createReq);

    // Describe namespace
    DescribeNamespaceRequest descReq =
        new DescribeNamespaceRequest().id(Arrays.asList("workspace"));
    DescribeNamespaceResponse descResp = namespaceClient.describeNamespace(descReq);
    assertNotNull(descResp);
    assertNotNull(descResp.getProperties());
  }

  @Test
  void testNamespaceExists() {
    // Create a namespace
    CreateNamespaceRequest createReq = new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createReq);

    // Check existence
    NamespaceExistsRequest existsReq = new NamespaceExistsRequest().id(Arrays.asList("workspace"));
    assertDoesNotThrow(() -> namespaceClient.namespaceExists(existsReq));

    // Check non-existent namespace
    NamespaceExistsRequest notExistsReq =
        new NamespaceExistsRequest().id(Arrays.asList("nonexistent"));
    LanceNamespaceException ex =
        assertThrows(
            LanceNamespaceException.class, () -> namespaceClient.namespaceExists(notExistsReq));
    assertEquals(ErrorCode.NAMESPACE_NOT_FOUND, ex.getErrorCode());
  }

  @Test
  void testDropNamespace() {
    // Create a namespace
    CreateNamespaceRequest createReq = new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createReq);

    // Drop namespace
    DropNamespaceRequest dropReq = new DropNamespaceRequest().id(Arrays.asList("workspace"));
    DropNamespaceResponse dropResp = namespaceClient.dropNamespace(dropReq);
    assertNotNull(dropResp);

    // Verify it's gone
    NamespaceExistsRequest existsReq = new NamespaceExistsRequest().id(Arrays.asList("workspace"));
    assertThrows(LanceNamespaceException.class, () -> namespaceClient.namespaceExists(existsReq));
  }

  @Test
  void testCreateTable() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Create table with data
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    CreateTableResponse createResp = namespaceClient.createTable(createReq, tableData);

    assertNotNull(createResp);
    assertNotNull(createResp.getLocation());
    assertTrue(createResp.getLocation().contains("test_table"));
    assertEquals(Long.valueOf(1), createResp.getVersion());
  }

  @Test
  void testListTables() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Create a table
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespaceClient.createTable(createReq, tableData);

    // List tables
    ListTablesRequest listReq = new ListTablesRequest().id(Arrays.asList("workspace"));
    ListTablesResponse listResp = namespaceClient.listTables(listReq);

    assertNotNull(listResp);
    assertNotNull(listResp.getTables());
    assertTrue(listResp.getTables().contains("test_table"));
  }

  @Test
  void testDescribeTable() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Create a table
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespaceClient.createTable(createReq, tableData);

    // Describe table
    DescribeTableRequest descReq =
        new DescribeTableRequest().id(Arrays.asList("workspace", "test_table"));
    DescribeTableResponse descResp = namespaceClient.describeTable(descReq);

    assertNotNull(descResp);
    assertNotNull(descResp.getLocation());
    assertTrue(descResp.getLocation().contains("test_table"));
  }

  @Test
  void testTableExists() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Create a table
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespaceClient.createTable(createReq, tableData);

    // Check existence
    TableExistsRequest existsReq =
        new TableExistsRequest().id(Arrays.asList("workspace", "test_table"));
    assertDoesNotThrow(() -> namespaceClient.tableExists(existsReq));

    // Check non-existent table
    TableExistsRequest notExistsReq =
        new TableExistsRequest().id(Arrays.asList("workspace", "nonexistent"));
    assertThrows(LanceNamespaceException.class, () -> namespaceClient.tableExists(notExistsReq));
  }

  @Test
  void testDropTable() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Create a table
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespaceClient.createTable(createReq, tableData);

    // Drop table
    DropTableRequest dropReq = new DropTableRequest().id(Arrays.asList("workspace", "test_table"));
    DropTableResponse dropResp = namespaceClient.dropTable(dropReq);
    assertNotNull(dropResp);

    // Verify it's gone
    TableExistsRequest existsReq =
        new TableExistsRequest().id(Arrays.asList("workspace", "test_table"));
    assertThrows(LanceNamespaceException.class, () -> namespaceClient.tableExists(existsReq));
  }

  @Test
  void testDescribeTableReturnsManagedVersioningWhenTrackingEnabled() throws Exception {
    // Create namespace with table_version_tracking_enabled and manifest_enabled
    DirectoryNamespace trackingNs = new DirectoryNamespace();
    Map<String, String> config = new HashMap<>();
    config.put("root", tempDir.toString());
    config.put("table_version_tracking_enabled", "true");
    config.put("manifest_enabled", "true");
    trackingNs.initialize(config, allocator);

    try {
      // Create parent namespace
      CreateNamespaceRequest createNsReq =
          new CreateNamespaceRequest().id(Arrays.asList("workspace"));
      trackingNs.createNamespace(createNsReq);

      // Create a table
      byte[] tableData = createTestTableData();
      CreateTableRequest createReq =
          new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
      trackingNs.createTable(createReq, tableData);

      // Describe table should return managedVersioning=true
      DescribeTableRequest descReq =
          new DescribeTableRequest().id(Arrays.asList("workspace", "test_table"));
      DescribeTableResponse descResp = trackingNs.describeTable(descReq);

      assertNotNull(descResp);
      assertNotNull(descResp.getLocation());
      assertTrue(
          Boolean.TRUE.equals(descResp.getManagedVersioning()),
          "Expected managedVersioning=true, got " + descResp.getManagedVersioning());
    } finally {
      trackingNs.close();
    }
  }

  @Test
  void testDescribeTableVersion() throws Exception {
    // Use multi-level table ID with manifest_enabled
    DirectoryNamespace trackingNs = new DirectoryNamespace();
    Map<String, String> config = new HashMap<>();
    config.put("root", tempDir.toString());
    config.put("manifest_enabled", "true");
    trackingNs.initialize(config, allocator);

    try {
      // Create parent namespace
      CreateNamespaceRequest createNsReq =
          new CreateNamespaceRequest().id(Arrays.asList("workspace"));
      trackingNs.createNamespace(createNsReq);

      // Create a table with multi-level ID
      byte[] tableData = createTestTableData();
      CreateTableRequest createReq =
          new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
      trackingNs.createTable(createReq, tableData);

      // Describe table version
      DescribeTableVersionRequest descReq =
          new DescribeTableVersionRequest()
              .id(Arrays.asList("workspace", "test_table"))
              .version(1L);
      DescribeTableVersionResponse descResp = trackingNs.describeTableVersion(descReq);

      assertNotNull(descResp);
      assertNotNull(descResp.getVersion());
      assertEquals(Long.valueOf(1), descResp.getVersion().getVersion());
      assertNotNull(descResp.getVersion().getManifestPath());
    } finally {
      trackingNs.close();
    }
  }

  /**
   * Creates a DirectoryNamespace configured for testing managed versioning with ops metrics.
   *
   * @param root The root path for the namespace
   * @return A DirectoryNamespace with table_version_tracking_enabled and ops_metrics_enabled
   */
  protected DirectoryNamespace createManagedVersioningNamespace(Path root) {
    Map<String, String> dirProps = new HashMap<>();
    dirProps.put("root", root.toString());
    dirProps.put("table_version_tracking_enabled", "true");
    dirProps.put("manifest_enabled", "true");
    dirProps.put("ops_metrics_enabled", "true");

    DirectoryNamespace ns = new DirectoryNamespace();
    try (BufferAllocator allocator = new RootAllocator()) {
      ns.initialize(dirProps, allocator);
    }
    return ns;
  }

  private static int getCreateTableVersionCount(DirectoryNamespace ns) {
    Map<String, Long> metrics = ns.retrieveOpsMetrics();
    return metrics.getOrDefault("create_table_version", 0L).intValue();
  }

  private static int getDescribeTableVersionCount(DirectoryNamespace ns) {
    Map<String, Long> metrics = ns.retrieveOpsMetrics();
    return metrics.getOrDefault("describe_table_version", 0L).intValue();
  }

  private static int getListTableVersionsCount(DirectoryNamespace ns) {
    Map<String, Long> metrics = ns.retrieveOpsMetrics();
    return metrics.getOrDefault("list_table_versions", 0L).intValue();
  }

  @Test
  void testExternalManifestStoreInvokesNamespaceApis(@TempDir Path managedVersioningTempDir)
      throws Exception {
    try (BufferAllocator allocator = new RootAllocator()) {
      // Create namespace with table_version_tracking_enabled and ops_metrics_enabled
      DirectoryNamespace namespaceClient =
          createManagedVersioningNamespace(managedVersioningTempDir);
      String tableName = "test_table";
      java.util.List<String> tableId = Arrays.asList(tableName);

      // Create schema and data
      Schema schema =
          new Schema(
              Arrays.asList(
                  new Field("a", FieldType.nullable(new ArrowType.Int(32, true)), null),
                  new Field("b", FieldType.nullable(new ArrowType.Int(32, true)), null)));

      try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
        IntVector aVector = (IntVector) root.getVector("a");
        IntVector bVector = (IntVector) root.getVector("b");

        aVector.allocateNew(2);
        bVector.allocateNew(2);

        aVector.set(0, 1);
        bVector.set(0, 2);
        aVector.set(1, 10);
        bVector.set(1, 20);

        aVector.setValueCount(2);
        bVector.setValueCount(2);
        root.setRowCount(2);

        ArrowReader testReader =
            new ArrowReader(allocator) {
              boolean firstRead = true;

              @Override
              public boolean loadNextBatch() {
                if (firstRead) {
                  firstRead = false;
                  return true;
                }
                return false;
              }

              @Override
              public long bytesRead() {
                return 0;
              }

              @Override
              protected void closeReadSource() {}

              @Override
              protected Schema readSchema() {
                return schema;
              }

              @Override
              public VectorSchemaRoot getVectorSchemaRoot() {
                return root;
              }
            };

        // Create dataset through namespace
        try (Dataset dataset =
            Dataset.write()
                .allocator(allocator)
                .reader(testReader)
                .namespaceClient(namespaceClient)
                .tableId(tableId)
                .mode(WriteParams.WriteMode.CREATE)
                .execute()) {
          assertEquals(2, dataset.countRows());
          assertEquals(1, dataset.version());
        }
      }

      // Verify describe_table returns managed_versioning=true
      DescribeTableRequest descReq = new DescribeTableRequest();
      descReq.setId(tableId);
      DescribeTableResponse descResp = namespaceClient.describeTable(descReq);

      assertEquals(
          Boolean.TRUE,
          descResp.getManagedVersioning(),
          "Expected managedVersioning=true when table_version_tracking_enabled");

      // Open dataset through namespace - this should call list_table_versions for latest
      int initialListCount = getListTableVersionsCount(namespaceClient);
      try (Dataset dsFromNamespace =
          Dataset.open()
              .allocator(allocator)
              .namespaceClient(namespaceClient)
              .tableId(tableId)
              .build()) {

        assertEquals(2, dsFromNamespace.countRows());
        assertEquals(1, dsFromNamespace.version());
      }
      assertEquals(
          initialListCount + 1,
          getListTableVersionsCount(namespaceClient),
          "list_table_versions should have been called once when opening latest version");

      // Verify create_table_version was called once during CREATE
      assertEquals(
          1,
          getCreateTableVersionCount(namespaceClient),
          "create_table_version should have been called once during CREATE");

      try (VectorSchemaRoot appendRoot = VectorSchemaRoot.create(schema, allocator)) {
        IntVector aVector = (IntVector) appendRoot.getVector("a");
        IntVector bVector = (IntVector) appendRoot.getVector("b");

        aVector.allocateNew(2);
        bVector.allocateNew(2);

        aVector.set(0, 100);
        bVector.set(0, 200);
        aVector.set(1, 1000);
        bVector.set(1, 2000);

        aVector.setValueCount(2);
        bVector.setValueCount(2);
        appendRoot.setRowCount(2);

        ArrowReader appendReader =
            new ArrowReader(allocator) {
              boolean firstRead = true;

              @Override
              public boolean loadNextBatch() {
                if (firstRead) {
                  firstRead = false;
                  return true;
                }
                return false;
              }

              @Override
              public long bytesRead() {
                return 0;
              }

              @Override
              protected void closeReadSource() {}

              @Override
              protected Schema readSchema() {
                return schema;
              }

              @Override
              public VectorSchemaRoot getVectorSchemaRoot() {
                return appendRoot;
              }
            };

        // Append through namespace
        try (Dataset dataset =
            Dataset.write()
                .allocator(allocator)
                .reader(appendReader)
                .namespaceClient(namespaceClient)
                .tableId(tableId)
                .mode(WriteParams.WriteMode.APPEND)
                .execute()) {
          assertEquals(4, dataset.countRows());
          assertEquals(2, dataset.version());
        }
      }

      assertEquals(
          2,
          getCreateTableVersionCount(namespaceClient),
          "create_table_version should have been called twice (once for CREATE, once for APPEND)");

      // Open latest version - should call list_table_versions
      int listCountBeforeLatest = getListTableVersionsCount(namespaceClient);
      try (Dataset latestDs =
          Dataset.open()
              .allocator(allocator)
              .namespaceClient(namespaceClient)
              .tableId(tableId)
              .build()) {

        assertEquals(4, latestDs.countRows());
        assertEquals(2, latestDs.version());
      }
      assertEquals(
          listCountBeforeLatest + 1,
          getListTableVersionsCount(namespaceClient),
          "list_table_versions should have been called once when opening latest version");

      // Open specific version (version 1) - should call describe_table_version
      int describeCountBeforeV1 = getDescribeTableVersionCount(namespaceClient);
      try (Dataset v1Ds =
          Dataset.open()
              .allocator(allocator)
              .namespaceClient(namespaceClient)
              .tableId(tableId)
              .readOptions(new ReadOptions.Builder().setVersion(1L).build())
              .build()) {

        assertEquals(2, v1Ds.countRows());
        assertEquals(1, v1Ds.version());
      }
      assertEquals(
          describeCountBeforeV1 + 1,
          getDescribeTableVersionCount(namespaceClient),
          "describe_table_version should have been called once when opening version 1");

      // Fork dev at main:1 and move it past main's latest version (dev gets 2 and 3), tag its
      // head, then open refs through the namespace: the ref must survive the namespace open and
      // resolve on the branch, including a branch version main does not have.
      try (Dataset latestDs =
          Dataset.open()
              .allocator(allocator)
              .namespaceClient(namespaceClient)
              .tableId(tableId)
              .build()) {
        try (Dataset devDs = latestDs.createBranch("dev", Ref.ofMain(1))) {
          devDs.updateConfig(Collections.singletonMap("step", "1"));
          devDs.updateConfig(Collections.singletonMap("step", "2"));
          assertEquals(3, devDs.version());
        }
        latestDs.tags().create("first", Ref.ofMain(1));
        latestDs.tags().create("dev_head", Ref.ofBranch("dev", 3));
      }
      Object[][] refCases = {
        {Ref.ofBranch("dev"), 3L, true},
        {Ref.ofBranch("dev", 3), 3L, true},
        {Ref.ofTag("dev_head"), 3L, true},
        {Ref.ofTag("first"), 1L, false},
      };
      for (Object[] refCase : refCases) {
        Ref ref = (Ref) refCase[0];
        try (Dataset refDs =
            Dataset.open()
                .allocator(allocator)
                .namespaceClient(namespaceClient)
                .tableId(tableId)
                .readOptions(new ReadOptions.Builder().setRef(ref).build())
                .build()) {
          assertEquals((long) refCase[1], refDs.version(), ref.toString());
          assertEquals(2, refDs.countRows(), ref.toString()); // main's latest has 4 rows
          assertEquals(refCase[2], refDs.uri().contains("tree/dev"), refDs.uri());
        }
      }

      namespaceClient.close();
    }
  }

  @Test
  void testDatasetBasedCommitBuilderWithNamespace(@TempDir Path managedVersioningTempDir)
      throws Exception {
    try (BufferAllocator allocator = new RootAllocator()) {
      DirectoryNamespace namespaceClient =
          createManagedVersioningNamespace(managedVersioningTempDir);
      String tableName = "test_table";
      List<String> tableId = Arrays.asList(tableName);

      Schema schema =
          new Schema(
              Arrays.asList(
                  new Field("id", FieldType.nullable(new ArrowType.Int(32, true)), null),
                  new Field("name", FieldType.nullable(new ArrowType.Utf8()), null)));

      // Create initial dataset through namespace using WriteDatasetBuilder
      try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
        IntVector idVector = (IntVector) root.getVector("id");
        VarCharVector nameVector = (VarCharVector) root.getVector("name");

        idVector.allocateNew(2);
        nameVector.allocateNew(2);
        idVector.set(0, 1);
        idVector.set(1, 2);
        nameVector.set(0, "Alice".getBytes());
        nameVector.set(1, "Bob".getBytes());
        idVector.setValueCount(2);
        nameVector.setValueCount(2);
        root.setRowCount(2);

        ArrowReader reader =
            new ArrowReader(allocator) {
              boolean firstRead = true;

              @Override
              public boolean loadNextBatch() {
                if (firstRead) {
                  firstRead = false;
                  return true;
                }
                return false;
              }

              @Override
              public long bytesRead() {
                return 0;
              }

              @Override
              protected void closeReadSource() {}

              @Override
              protected Schema readSchema() {
                return schema;
              }

              @Override
              public VectorSchemaRoot getVectorSchemaRoot() {
                return root;
              }
            };

        try (Dataset dataset =
            Dataset.write()
                .allocator(allocator)
                .reader(reader)
                .namespaceClient(namespaceClient)
                .tableId(tableId)
                .mode(WriteParams.WriteMode.CREATE)
                .execute()) {
          assertEquals(2, dataset.countRows());
          assertEquals(1, dataset.version());
        }
      }

      // Verify initial create used createTableVersion once
      assertEquals(
          1,
          getCreateTableVersionCount(namespaceClient),
          "create_table_version should be called once during CREATE");

      // Open dataset through namespace (returns dataset with managed versioning)
      Dataset existingDataset =
          Dataset.open()
              .allocator(allocator)
              .namespaceClient(namespaceClient)
              .tableId(tableId)
              .build();

      // Get the dataset URI for Fragment.create()
      String datasetUri = existingDataset.uri();

      // Create a new fragment independently (simulating Spark worker behavior)
      List<FragmentMetadata> fragments;
      try (VectorSchemaRoot appendRoot = VectorSchemaRoot.create(schema, allocator)) {
        IntVector idVector = (IntVector) appendRoot.getVector("id");
        VarCharVector nameVector = (VarCharVector) appendRoot.getVector("name");

        idVector.allocateNew(2);
        nameVector.allocateNew(2);
        idVector.set(0, 3);
        idVector.set(1, 4);
        nameVector.set(0, "Charlie".getBytes());
        nameVector.set(1, "Diana".getBytes());
        idVector.setValueCount(2);
        nameVector.setValueCount(2);
        appendRoot.setRowCount(2);

        fragments =
            Fragment.create(datasetUri, allocator, appendRoot, new WriteParams.Builder().build());
      }

      // Commit using dataset-based CommitBuilder WITH namespace (the new path)
      int createCountBefore = getCreateTableVersionCount(namespaceClient);
      try (Transaction txn =
              new Transaction.Builder()
                  .readVersion(existingDataset.version())
                  .operation(Append.builder().fragments(fragments).build())
                  .build();
          Dataset committed =
              new CommitBuilder(existingDataset)
                  .namespaceClient(namespaceClient)
                  .tableId(tableId)
                  .execute(txn)) {
        assertEquals(2, committed.version());
        assertEquals(4, committed.countRows());
      }

      // Verify createTableVersion was called for the dataset-based commit
      assertEquals(
          createCountBefore + 1,
          getCreateTableVersionCount(namespaceClient),
          "create_table_version should be called for dataset-based CommitBuilder with namespace");

      // Verify the data is accessible through namespace
      try (Dataset latestDs =
          Dataset.open()
              .allocator(allocator)
              .namespaceClient(namespaceClient)
              .tableId(tableId)
              .build()) {
        assertEquals(4, latestDs.countRows());
        assertEquals(2, latestDs.version());
      }

      existingDataset.close();
      namespaceClient.close();
    }
  }

  @Test
  void testConcurrentCreateAndDropWithSingleInstance() throws Exception {
    // Initialize namespace first - create parent namespace to ensure __manifest table
    // is created before concurrent operations
    CreateNamespaceRequest createNsReq = new CreateNamespaceRequest().id(Arrays.asList("test_ns"));
    namespaceClient.createNamespace(createNsReq);

    int numTables = 10;
    ExecutorService executor = Executors.newFixedThreadPool(numTables);
    CountDownLatch startLatch = new CountDownLatch(1);
    CountDownLatch doneLatch = new CountDownLatch(numTables);
    AtomicInteger successCount = new AtomicInteger(0);
    AtomicInteger failCount = new AtomicInteger(0);

    for (int i = 0; i < numTables; i++) {
      final int tableIndex = i;
      executor.submit(
          () -> {
            try {
              startLatch.await();

              String tableName = "concurrent_table_" + tableIndex;
              byte[] tableData = createTestTableData();

              CreateTableRequest createReq =
                  new CreateTableRequest().id(Arrays.asList("test_ns", tableName));
              namespaceClient.createTable(createReq, tableData);

              DropTableRequest dropReq =
                  new DropTableRequest().id(Arrays.asList("test_ns", tableName));
              namespaceClient.dropTable(dropReq);

              successCount.incrementAndGet();
            } catch (Exception e) {
              failCount.incrementAndGet();
            } finally {
              doneLatch.countDown();
            }
          });
    }

    startLatch.countDown();
    assertTrue(doneLatch.await(60, TimeUnit.SECONDS), "Timed out waiting for tasks to complete");

    executor.shutdown();
    assertTrue(executor.awaitTermination(10, TimeUnit.SECONDS));

    assertEquals(numTables, successCount.get(), "All tasks should succeed");
    assertEquals(0, failCount.get(), "No tasks should fail");

    ListTablesRequest listReq = new ListTablesRequest().id(Arrays.asList("test_ns"));
    ListTablesResponse listResp = namespaceClient.listTables(listReq);
    assertEquals(0, listResp.getTables().size(), "All tables should be dropped");
  }

  @Test
  void testConcurrentCreateAndDropWithMultipleInstances() throws Exception {
    // Initialize namespace first with a single instance to ensure __manifest
    // table is created and parent namespace exists before concurrent operations
    DirectoryNamespace initNs = new DirectoryNamespace();
    Map<String, String> initConfig = new HashMap<>();
    initConfig.put("root", tempDir.toString());
    initConfig.put("inline_optimization_enabled", "false");
    initNs.initialize(initConfig, allocator);

    CreateNamespaceRequest createNsReq = new CreateNamespaceRequest().id(Arrays.asList("test_ns"));
    initNs.createNamespace(createNsReq);
    initNs.close();

    int numTables = 10;
    ExecutorService executor = Executors.newFixedThreadPool(numTables);
    CountDownLatch startLatch = new CountDownLatch(1);
    CountDownLatch doneLatch = new CountDownLatch(numTables);
    AtomicInteger successCount = new AtomicInteger(0);
    AtomicInteger failCount = new AtomicInteger(0);
    List<DirectoryNamespace> namespaces = new ArrayList<>();

    for (int i = 0; i < numTables; i++) {
      final int tableIndex = i;
      executor.submit(
          () -> {
            DirectoryNamespace localNs = null;
            try {
              startLatch.await();

              localNs = new DirectoryNamespace();
              Map<String, String> config = new HashMap<>();
              config.put("root", tempDir.toString());
              config.put("inline_optimization_enabled", "false");
              localNs.initialize(config, allocator);

              synchronized (namespaces) {
                namespaces.add(localNs);
              }

              String tableName = "multi_ns_table_" + tableIndex;
              byte[] tableData = createTestTableData();

              CreateTableRequest createReq =
                  new CreateTableRequest().id(Arrays.asList("test_ns", tableName));
              localNs.createTable(createReq, tableData);

              DropTableRequest dropReq =
                  new DropTableRequest().id(Arrays.asList("test_ns", tableName));
              localNs.dropTable(dropReq);

              successCount.incrementAndGet();
            } catch (Exception e) {
              failCount.incrementAndGet();
            } finally {
              doneLatch.countDown();
            }
          });
    }

    startLatch.countDown();
    assertTrue(doneLatch.await(60, TimeUnit.SECONDS), "Timed out waiting for tasks to complete");

    executor.shutdown();
    assertTrue(executor.awaitTermination(10, TimeUnit.SECONDS));

    // Close all namespace instances
    for (DirectoryNamespace ns : namespaces) {
      try {
        ns.close();
      } catch (Exception e) {
        // Ignore
      }
    }

    assertEquals(numTables, successCount.get(), "All tasks should succeed");
    assertEquals(0, failCount.get(), "No tasks should fail");

    // Verify with a fresh namespace
    DirectoryNamespace verifyNs = new DirectoryNamespace();
    Map<String, String> config = new HashMap<>();
    config.put("root", tempDir.toString());
    verifyNs.initialize(config, allocator);

    ListTablesRequest listReq = new ListTablesRequest().id(Arrays.asList("test_ns"));
    ListTablesResponse listResp = verifyNs.listTables(listReq);
    assertEquals(0, listResp.getTables().size(), "All tables should be dropped");

    verifyNs.close();
  }

  @Test
  void testConcurrentCreateThenDropFromDifferentInstance() throws Exception {
    // Initialize namespace first with a single instance to ensure __manifest
    // table is created and parent namespace exists before concurrent operations
    DirectoryNamespace initNs = new DirectoryNamespace();
    Map<String, String> initConfig = new HashMap<>();
    initConfig.put("root", tempDir.toString());
    initConfig.put("inline_optimization_enabled", "false");
    initNs.initialize(initConfig, allocator);

    CreateNamespaceRequest createNsReq = new CreateNamespaceRequest().id(Arrays.asList("test_ns"));
    initNs.createNamespace(createNsReq);
    initNs.close();

    int numTables = 10;

    // First, create all tables using separate namespace instances
    ExecutorService createExecutor = Executors.newFixedThreadPool(numTables);
    CountDownLatch createStartLatch = new CountDownLatch(1);
    CountDownLatch createDoneLatch = new CountDownLatch(numTables);
    AtomicInteger createSuccessCount = new AtomicInteger(0);
    List<DirectoryNamespace> createNamespaces = new ArrayList<>();

    for (int i = 0; i < numTables; i++) {
      final int tableIndex = i;
      createExecutor.submit(
          () -> {
            DirectoryNamespace localNs = null;
            try {
              createStartLatch.await();

              localNs = new DirectoryNamespace();
              Map<String, String> config = new HashMap<>();
              config.put("root", tempDir.toString());
              config.put("inline_optimization_enabled", "false");
              localNs.initialize(config, allocator);

              synchronized (createNamespaces) {
                createNamespaces.add(localNs);
              }

              String tableName = "cross_instance_table_" + tableIndex;
              byte[] tableData = createTestTableData();

              CreateTableRequest createReq =
                  new CreateTableRequest().id(Arrays.asList("test_ns", tableName));
              localNs.createTable(createReq, tableData);

              createSuccessCount.incrementAndGet();
            } catch (Exception e) {
              // Ignore - test will fail on assertion
            } finally {
              createDoneLatch.countDown();
            }
          });
    }

    createStartLatch.countDown();
    assertTrue(createDoneLatch.await(60, TimeUnit.SECONDS), "Timed out waiting for creates");
    createExecutor.shutdown();

    assertEquals(numTables, createSuccessCount.get(), "All creates should succeed");

    // Close create namespaces
    for (DirectoryNamespace ns : createNamespaces) {
      try {
        ns.close();
      } catch (Exception e) {
        // Ignore
      }
    }

    // Now drop all tables using NEW namespace instances
    ExecutorService dropExecutor = Executors.newFixedThreadPool(numTables);
    CountDownLatch dropStartLatch = new CountDownLatch(1);
    CountDownLatch dropDoneLatch = new CountDownLatch(numTables);
    AtomicInteger dropSuccessCount = new AtomicInteger(0);
    AtomicInteger dropFailCount = new AtomicInteger(0);
    List<DirectoryNamespace> dropNamespaces = new ArrayList<>();

    for (int i = 0; i < numTables; i++) {
      final int tableIndex = i;
      dropExecutor.submit(
          () -> {
            DirectoryNamespace localNs = null;
            try {
              dropStartLatch.await();

              localNs = new DirectoryNamespace();
              Map<String, String> config = new HashMap<>();
              config.put("root", tempDir.toString());
              config.put("inline_optimization_enabled", "false");
              localNs.initialize(config, allocator);

              synchronized (dropNamespaces) {
                dropNamespaces.add(localNs);
              }

              String tableName = "cross_instance_table_" + tableIndex;

              DropTableRequest dropReq =
                  new DropTableRequest().id(Arrays.asList("test_ns", tableName));
              localNs.dropTable(dropReq);

              dropSuccessCount.incrementAndGet();
            } catch (Exception e) {
              dropFailCount.incrementAndGet();
            } finally {
              dropDoneLatch.countDown();
            }
          });
    }

    dropStartLatch.countDown();
    assertTrue(dropDoneLatch.await(60, TimeUnit.SECONDS), "Timed out waiting for drops");
    dropExecutor.shutdown();

    // Close drop namespaces
    for (DirectoryNamespace ns : dropNamespaces) {
      try {
        ns.close();
      } catch (Exception e) {
        // Ignore
      }
    }

    assertEquals(numTables, dropSuccessCount.get(), "All drops should succeed");
    assertEquals(0, dropFailCount.get(), "No drops should fail");
  }

  @Test
  void testCountTableRows() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Create a table with 3 rows
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespaceClient.createTable(createReq, tableData);

    // Count rows
    CountTableRowsRequest countReq =
        new CountTableRowsRequest().id(Arrays.asList("workspace", "test_table"));
    long count = namespaceClient.countTableRows(countReq).getCount();
    assertEquals(3, count);
  }

  @Test
  void testCountTableRowsWithFilter() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Create a table with 3 rows (ages: 30, 25, 35)
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespaceClient.createTable(createReq, tableData);

    // Count rows with predicate
    CountTableRowsRequest countReq =
        new CountTableRowsRequest()
            .id(Arrays.asList("workspace", "test_table"))
            .predicate("age > 28");
    long count = namespaceClient.countTableRows(countReq).getCount();
    assertEquals(2, count); // Alice (30) and Charlie (35)
  }

  @Test
  void testInsertIntoTable() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Create a table with 3 rows
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespaceClient.createTable(createReq, tableData);

    // Insert more data
    byte[] newData = createTestTableData(); // Another 3 rows
    InsertIntoTableRequest insertReq =
        new InsertIntoTableRequest().id(Arrays.asList("workspace", "test_table")).mode("append");
    InsertIntoTableResponse insertResp = namespaceClient.insertIntoTable(insertReq, newData);
    assertNotNull(insertResp);
    assertEquals(Long.valueOf(3), insertResp.getNumInsertedRows());
    assertEquals(Long.valueOf(2), insertResp.getVersion());

    // Verify row count increased
    CountTableRowsRequest countReq =
        new CountTableRowsRequest().id(Arrays.asList("workspace", "test_table"));
    long count = namespaceClient.countTableRows(countReq).getCount();
    assertEquals(6, count);
  }

  @Test
  void testQueryTable() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Create a table with 3 rows
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespaceClient.createTable(createReq, tableData);

    // Query table - just verify we can execute a simple query
    QueryTableRequest queryReq =
        new QueryTableRequest()
            .id(Arrays.asList("workspace", "test_table"))
            .k(10)
            .vector(new QueryTableRequestVector());
    byte[] resultBytes = namespaceClient.queryTable(queryReq).getData();
    assertNotNull(resultBytes);
    assertTrue(resultBytes.length > 0);
  }

  /**
   * Arrow Java has no 32 or 64-bit decimal vector, so query results widen Decimal32 to Decimal128
   * and Decimal32 IPC data from Java is rejected.
   */
  @Test
  void testDecimal32CrossesTheNamespaceBoundaryAsDecimal128() throws Exception {
    // Directory mode keeps a table at <root>/<name>.lance; write it as 2.3 there.
    Schema idSchema =
        new Schema(
            Collections.singletonList(
                new Field("id", FieldType.nullable(new ArrowType.Int(32, true)), null)));
    try (VectorSchemaRoot root = VectorSchemaRoot.create(idSchema, allocator)) {
      IntVector ids = (IntVector) root.getVector("id");
      ids.allocateNew(3);
      for (int i = 0; i < 3; i++) {
        ids.set(i, i + 1);
      }
      ids.setValueCount(3);
      root.setRowCount(3);
      Dataset.create(
              allocator,
              tempDir.resolve("decimals.lance").toString(),
              idSchema,
              new WriteParams.Builder().withDataStorageVersion("next").build())
          .close();
      List<FragmentMetadata> fragments =
          Fragment.create(
              tempDir.resolve("decimals.lance").toString(),
              allocator,
              root,
              new WriteParams.Builder()
                  .withMode(WriteParams.WriteMode.APPEND)
                  .withDataStorageVersion("next")
                  .build());
      Dataset.commit(
              allocator,
              tempDir.resolve("decimals.lance").toString(),
              new FragmentOperation.Append(fragments),
              Optional.of(1L))
          .close();
    }
    try (Dataset dataset = Dataset.open(tempDir.resolve("decimals.lance").toString(), allocator)) {
      dataset.addColumns(
          new SqlExpressions.Builder()
              .withExpression("d", "arrow_cast(id, 'Decimal32(9, 2)')")
              .build(),
          Optional.empty());
    }

    byte[] result =
        namespaceClient
            .queryTable(
                new QueryTableRequest()
                    .id(Arrays.asList("decimals"))
                    .k(10)
                    .vector(new QueryTableRequestVector()))
            .getData();
    List<BigDecimal> values = new ArrayList<>();
    try (ArrowFileReader reader =
        new ArrowFileReader(new ByteArrayReadableSeekableByteChannel(result), allocator)) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        assertEquals(new ArrowType.Decimal(9, 2, 128), root.getSchema().findField("d").getType());
        DecimalVector d = (DecimalVector) root.getVector("d");
        for (int i = 0; i < d.getValueCount(); i++) {
          values.add(d.getObject(i));
        }
      }
    }
    values.sort(null);
    assertEquals(
        Arrays.asList(new BigDecimal("1.00"), new BigDecimal("2.00"), new BigDecimal("3.00")),
        values);

    Schema decimal32Schema =
        new Schema(
            Collections.singletonList(
                new Field("d", FieldType.nullable(new ArrowType.Decimal(9, 2, 32)), null)));
    byte[] decimal32Data;
    try (VectorSchemaRoot root = VectorSchemaRoot.create(decimal32Schema, allocator)) {
      root.allocateNew();
      root.setRowCount(0);
      ByteArrayOutputStream out = new ByteArrayOutputStream();
      try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
        writer.writeBatch();
      }
      decimal32Data = out.toByteArray();
    }
    UnsupportedOperationException insertError =
        assertThrows(
            UnsupportedOperationException.class,
            () ->
                namespaceClient.insertIntoTable(
                    new InsertIntoTableRequest().id(Arrays.asList("decimals")), decimal32Data));
    assertTrue(insertError.getMessage().contains("Column 'd'"), insertError.getMessage());
    assertTrue(insertError.getMessage().contains("Decimal128"), insertError.getMessage());

    UnsupportedOperationException createError =
        assertThrows(
            UnsupportedOperationException.class,
            () ->
                namespaceClient.createTable(
                    new CreateTableRequest().id(Arrays.asList("decimals_new")), decimal32Data));
    assertTrue(createError.getMessage().contains("Column 'd'"), createError.getMessage());
    assertTrue(createError.getMessage().contains("Decimal128"), createError.getMessage());

    UnsupportedOperationException mergeError =
        assertThrows(
            UnsupportedOperationException.class,
            () ->
                namespaceClient.mergeInsertIntoTable(
                    new MergeInsertIntoTableRequest()
                        .id(Arrays.asList("decimals"))
                        .addOnItem("d")
                        .whenNotMatchedInsertAll(true),
                    decimal32Data));
    assertTrue(mergeError.getMessage().contains("Column 'd'"), mergeError.getMessage());
    assertTrue(mergeError.getMessage().contains("Decimal128"), mergeError.getMessage());
  }

  @Test
  void testDecimal128NarrowedOnInsertAndMergeInsert() throws Exception {
    List<String> tableId = Arrays.asList("decimals_narrow");
    DeclareTableResponse declared =
        namespaceClient.declareTable(new DeclareTableRequest().id(tableId));
    String location = declared.getLocation();

    Field nestedTargetField =
        new Field(
            "s",
            FieldType.nullable(ArrowType.Struct.INSTANCE),
            Collections.singletonList(
                new Field("amount", FieldType.nullable(new ArrowType.Decimal(9, 2, 32)), null)));
    Schema targetSchema =
        new Schema(
            Arrays.asList(
                new Field("id", FieldType.notNullable(new ArrowType.Int(32, true)), null),
                new Field("d", FieldType.nullable(new ArrowType.Decimal(9, 2, 32)), null),
                nestedTargetField));
    Dataset.create(
            allocator,
            location,
            targetSchema,
            new WriteParams.Builder().withDataStorageVersion("next").build())
        .close();

    // Default mode (null => append) narrows both non-null and null decimal/struct rows.
    byte[] defaultModeIpc =
        createNestedDecimal128Ipc(
            new int[] {1, 2},
            new BigDecimal[] {new BigDecimal("12.34"), null},
            new BigDecimal[] {new BigDecimal("5.60"), null});
    InsertIntoTableResponse insertResp =
        namespaceClient.insertIntoTable(new InsertIntoTableRequest().id(tableId), defaultModeIpc);
    assertEquals(2L, insertResp.getNumInsertedRows());
    assertEquals(2L, insertResp.getVersion());

    // Explicit append inserts row 3, which remains untouched by mergeInsertIntoTable below.
    byte[] appendIpc =
        createNestedDecimal128Ipc(
            new int[] {3},
            new BigDecimal[] {new BigDecimal("3.25")},
            new BigDecimal[] {new BigDecimal("-1.50")});
    InsertIntoTableResponse appendResp =
        namespaceClient.insertIntoTable(
            new InsertIntoTableRequest().id(tableId).mode("append"), appendIpc);
    assertEquals(1L, appendResp.getNumInsertedRows());
    assertEquals(3L, appendResp.getVersion());

    byte[] mergeIpc =
        createNestedDecimal128Ipc(
            new int[] {1},
            new BigDecimal[] {new BigDecimal("-9.50")},
            new BigDecimal[] {new BigDecimal("8.25")});
    MergeInsertIntoTableResponse mergeResp =
        namespaceClient.mergeInsertIntoTable(
            new MergeInsertIntoTableRequest()
                .id(tableId)
                .addOnItem("id")
                .whenMatchedUpdateAll(true)
                .whenNotMatchedInsertAll(true),
            mergeIpc);
    assertEquals(1L, mergeResp.getNumUpdatedRows());
    assertEquals(4L, mergeResp.getVersion());

    // Confirm on-disk types remained Decimal32(9, 2) for both top-level and nested columns.
    try (Dataset dataset = Dataset.open(location, allocator)) {
      ArrowType expectedDecimal32 = new ArrowType.Decimal(9, 2, 32);
      assertEquals(
          expectedDecimal32,
          dataset.getLanceSchema().fields().stream()
              .filter(f -> f.getName().equals("d"))
              .findFirst()
              .orElseThrow()
              .getType());
      assertEquals(
          expectedDecimal32,
          dataset.getLanceSchema().fields().stream()
              .filter(f -> f.getName().equals("s"))
              .findFirst()
              .orElseThrow()
              .getChildren()
              .stream()
              .filter(f -> f.getName().equals("amount"))
              .findFirst()
              .orElseThrow()
              .getType());
    }

    byte[] queryResult =
        namespaceClient
            .queryTable(
                new QueryTableRequest().id(tableId).k(10).vector(new QueryTableRequestVector()))
            .getData();
    Map<Integer, List<BigDecimal>> rowsById = new HashMap<>();
    try (ArrowFileReader reader =
        new ArrowFileReader(new ByteArrayReadableSeekableByteChannel(queryResult), allocator)) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        IntVector idVec = (IntVector) root.getVector("id");
        DecimalVector dVec = (DecimalVector) root.getVector("d");
        StructVector sVec = (StructVector) root.getVector("s");
        DecimalVector amountVec = sVec.getChild("amount", DecimalVector.class);
        for (int i = 0; i < root.getRowCount(); i++) {
          BigDecimal dVal = dVec.isNull(i) ? null : dVec.getObject(i);
          BigDecimal sVal = sVec.isNull(i) ? null : amountVec.getObject(i);
          rowsById.put(idVec.get(i), Arrays.asList(dVal, sVal));
        }
      }
    }
    assertEquals(3, rowsById.size());
    assertEquals(Arrays.asList(new BigDecimal("-9.50"), new BigDecimal("8.25")), rowsById.get(1));
    assertEquals(Arrays.asList((BigDecimal) null, null), rowsById.get(2));
    assertEquals(Arrays.asList(new BigDecimal("3.25"), new BigDecimal("-1.50")), rowsById.get(3));

    // Overflowing Decimal128 throws InvalidInputException for both insert and mergeInsert,
    // leaving the table at v4.
    byte[] overflowIpc =
        createNestedDecimal128Ipc(
            new int[] {4},
            new BigDecimal[] {new BigDecimal("10000000.00")},
            new BigDecimal[] {new BigDecimal("1.00")});
    InvalidInputException overflow =
        assertThrows(
            InvalidInputException.class,
            () ->
                namespaceClient.insertIntoTable(
                    new InsertIntoTableRequest().id(tableId).mode("append"), overflowIpc));
    assertTrue(overflow.getMessage().contains("Column 'd'"), overflow.getMessage());
    assertTrue(overflow.getMessage().contains("Decimal32(9, 2)"), overflow.getMessage());

    byte[] nestedOverflowIpc =
        createNestedDecimal128Ipc(
            new int[] {1},
            new BigDecimal[] {new BigDecimal("1.00")},
            new BigDecimal[] {new BigDecimal("10000000.00")});
    InvalidInputException mergeOverflow =
        assertThrows(
            InvalidInputException.class,
            () ->
                namespaceClient.mergeInsertIntoTable(
                    new MergeInsertIntoTableRequest()
                        .id(tableId)
                        .addOnItem("id")
                        .whenMatchedUpdateAll(true)
                        .whenNotMatchedInsertAll(true),
                    nestedOverflowIpc));
    assertTrue(
        mergeOverflow.getMessage().contains("Column 's.amount'"), mergeOverflow.getMessage());
    assertTrue(mergeOverflow.getMessage().contains("Decimal32(9, 2)"), mergeOverflow.getMessage());

    try (Dataset dataset = Dataset.open(location, allocator)) {
      assertEquals(4L, dataset.version());
    }

    // Overwrite mode replaces the schema with Decimal128 without narrowing.
    namespaceClient.insertIntoTable(
        new InsertIntoTableRequest().id(tableId).mode("overwrite"), overflowIpc);
    try (Dataset dataset = Dataset.open(location, allocator)) {
      assertEquals(
          new ArrowType.Decimal(18, 2, 128),
          dataset.getLanceSchema().fields().stream()
              .filter(f -> f.getName().equals("d"))
              .findFirst()
              .orElseThrow()
              .getType());
    }
  }

  private byte[] createNestedDecimal128Ipc(int[] ids, BigDecimal[] dVals, BigDecimal[] nestedVals)
      throws IOException {
    Field nestedField =
        new Field(
            "s",
            FieldType.nullable(ArrowType.Struct.INSTANCE),
            Collections.singletonList(
                new Field("amount", FieldType.nullable(new ArrowType.Decimal(18, 2, 128)), null)));
    Schema schema =
        new Schema(
            Arrays.asList(
                new Field("id", FieldType.notNullable(new ArrowType.Int(32, true)), null),
                new Field("d", FieldType.nullable(new ArrowType.Decimal(18, 2, 128)), null),
                nestedField));
    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      IntVector idVec = (IntVector) root.getVector("id");
      DecimalVector dVec = (DecimalVector) root.getVector("d");
      StructVector s = (StructVector) root.getVector("s");
      DecimalVector amountVec = s.getChild("amount", DecimalVector.class);
      for (int i = 0; i < ids.length; i++) {
        idVec.setSafe(i, ids[i]);
        if (dVals[i] == null) {
          dVec.setNull(i);
        } else {
          dVec.setSafe(i, dVals[i]);
        }
        if (nestedVals[i] == null) {
          s.setNull(i);
        } else {
          s.setIndexDefined(i);
          amountVec.setSafe(i, nestedVals[i]);
        }
      }
      root.setRowCount(ids.length);
      ByteArrayOutputStream out = new ByteArrayOutputStream();
      try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
        writer.start();
        writer.writeBatch();
        writer.end();
      }
      return out.toByteArray();
    }
  }

  @Test
  void testListTableVersions() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Create a table
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespaceClient.createTable(createReq, tableData);

    // List versions
    ListTableVersionsRequest listReq =
        new ListTableVersionsRequest().id(Arrays.asList("workspace", "test_table"));
    ListTableVersionsResponse listResp = namespaceClient.listTableVersions(listReq);
    assertNotNull(listResp);
    assertNotNull(listResp.getVersions());
    assertTrue(listResp.getVersions().size() >= 1);
  }

  @Test
  void testRegisterTable() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // First create a table directly to get a valid location
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "source_table"));
    CreateTableResponse createResp = namespaceClient.createTable(createReq, tableData);
    String location = createResp.getLocation();

    // Register the table under a new name (using relative path)
    String relativePath = "source_table.lance";
    RegisterTableRequest registerReq =
        new RegisterTableRequest()
            .id(Arrays.asList("workspace", "registered_table"))
            .location(relativePath);
    RegisterTableResponse registerResp = namespaceClient.registerTable(registerReq);
    assertNotNull(registerResp);

    // Verify the registered table exists
    TableExistsRequest existsReq =
        new TableExistsRequest().id(Arrays.asList("workspace", "registered_table"));
    assertDoesNotThrow(() -> namespaceClient.tableExists(existsReq));
  }

  @Test
  void testDeclareTable() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Declare a table
    DeclareTableRequest declareReq =
        new DeclareTableRequest().id(Arrays.asList("workspace", "declared_table"));
    DeclareTableResponse declareResp = namespaceClient.declareTable(declareReq);
    assertNotNull(declareResp);
    assertNotNull(declareResp.getLocation());

    DescribeTableRequest descReq =
        new DescribeTableRequest().id(Arrays.asList("workspace", "declared_table"));
    DescribeTableResponse descResp = namespaceClient.describeTable(descReq);
    assertNull(descResp.getIsOnlyDeclared());

    DescribeTableRequest checkReq =
        new DescribeTableRequest()
            .id(Arrays.asList("workspace", "declared_table"))
            .checkDeclared(true);
    DescribeTableResponse checkResp = namespaceClient.describeTable(checkReq);
    assertEquals(Boolean.TRUE, checkResp.getIsOnlyDeclared());
  }

  @Test
  void testDeregisterTable() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Create a table
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespaceClient.createTable(createReq, tableData);

    // Deregister the table
    DeregisterTableRequest deregisterReq =
        new DeregisterTableRequest().id(Arrays.asList("workspace", "test_table"));
    DeregisterTableResponse deregisterResp = namespaceClient.deregisterTable(deregisterReq);
    assertNotNull(deregisterResp);

    // Verify the table no longer exists
    TableExistsRequest existsReq =
        new TableExistsRequest().id(Arrays.asList("workspace", "test_table"));
    assertThrows(LanceNamespaceException.class, () -> namespaceClient.tableExists(existsReq));
  }

  @Test
  void testListTableIndices() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespaceClient.createNamespace(createNsReq);

    // Create a table
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespaceClient.createTable(createReq, tableData);

    // List indices (should be empty initially)
    ListTableIndicesRequest listReq =
        new ListTableIndicesRequest().id(Arrays.asList("workspace", "test_table"));
    ListTableIndicesResponse listResp = namespaceClient.listTableIndices(listReq);
    assertNotNull(listResp);
    assertNotNull(listResp.getIndexes());
    assertEquals(0, listResp.getIndexes().size());
  }

  @Test
  void testCreateScalarIndex() throws Exception {
    // Create table at root level
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq = new CreateTableRequest().id(Arrays.asList("test_table"));
    namespaceClient.createTable(createReq, tableData);

    // Create scalar index on 'id' column
    CreateTableIndexRequest createIndexReq =
        new CreateTableIndexRequest()
            .id(Arrays.asList("test_table"))
            .column("id")
            .indexType("BTREE")
            .name("id_idx");
    CreateTableIndexResponse response = namespaceClient.createTableIndex(createIndexReq);
    assertNotNull(response);

    // List indices to verify
    ListTableIndicesRequest listReq = new ListTableIndicesRequest().id(Arrays.asList("test_table"));
    ListTableIndicesResponse listResp = namespaceClient.listTableIndices(listReq);
    assertNotNull(listResp);
    assertNotNull(listResp.getIndexes());
    assertEquals(1, listResp.getIndexes().size());
    assertEquals("id_idx", listResp.getIndexes().get(0).getIndexName());
    assertTrue(listResp.getIndexes().get(0).getColumns().contains("id"));
  }

  @Test
  void testDescribeAndDropTableIndexForwardIndexNameWithoutMutation() throws Exception {
    List<String> tableId = Arrays.asList("index_param_table");
    namespaceClient.createTable(new CreateTableRequest().id(tableId), createTestTableData());
    namespaceClient.createTableIndex(
        new CreateTableIndexRequest().id(tableId).column("id").indexType("BTREE").name("idx_a"));
    namespaceClient.createTableIndex(
        new CreateTableIndexRequest().id(tableId).column("age").indexType("BITMAP").name("idx_b"));

    // Explicit indexName populates missing request.indexName without mutating the request.
    DescribeTableIndexStatsRequest nullNameStatsReq =
        new DescribeTableIndexStatsRequest().id(tableId);
    DescribeTableIndexStatsResponse statsA =
        namespaceClient.describeTableIndexStats(nullNameStatsReq, "idx_a");
    assertNotNull(statsA);
    assertEquals(Long.valueOf(3L), statsA.getNumIndexedRows());
    assertNull(nullNameStatsReq.getIndexName());

    DescribeTableIndexStatsResponse statsB =
        namespaceClient.describeTableIndexStats(nullNameStatsReq, "idx_b");
    assertNotNull(statsB);
    assertEquals(Long.valueOf(3L), statsB.getNumIndexedRows());
    assertNotEquals(statsA.getIndexType(), statsB.getIndexType());
    assertNull(nullNameStatsReq.getIndexName());

    // Explicit indexName overrides a differing request.indexName without mutating the request.
    DescribeTableIndexStatsRequest statsReqWithIdxA =
        new DescribeTableIndexStatsRequest().id(tableId).indexName("idx_a");
    DescribeTableIndexStatsResponse overriddenStats =
        namespaceClient.describeTableIndexStats(statsReqWithIdxA, "idx_b");
    assertEquals(statsB.getIndexType(), overriddenStats.getIndexType());
    assertEquals("idx_a", statsReqWithIdxA.getIndexName());

    // Matching indexName succeeds and leaves request unchanged.
    DescribeTableIndexStatsResponse matchingStats =
        namespaceClient.describeTableIndexStats(statsReqWithIdxA, "idx_a");
    assertEquals(statsA.getIndexType(), matchingStats.getIndexType());
    assertEquals("idx_a", statsReqWithIdxA.getIndexName());

    // Null or empty indexName falls back to request.indexName.
    assertEquals(
        statsA.getIndexType(),
        namespaceClient.describeTableIndexStats(statsReqWithIdxA, null).getIndexType());
    assertEquals(
        statsA.getIndexType(),
        namespaceClient.describeTableIndexStats(statsReqWithIdxA, "").getIndexType());
    assertEquals("idx_a", statsReqWithIdxA.getIndexName());

    // Explicit indexName on dropTableIndex targets idx_b, leaving idx_a intact and request clean.
    DropTableIndexRequest dropReqWithIdxA =
        new DropTableIndexRequest().id(tableId).indexName("idx_a");
    DropTableIndexResponse dropBResp = namespaceClient.dropTableIndex(dropReqWithIdxA, "idx_b");
    assertNotNull(dropBResp);
    assertEquals("idx_a", dropReqWithIdxA.getIndexName());

    ListTableIndicesResponse afterDropB =
        namespaceClient.listTableIndices(new ListTableIndicesRequest().id(tableId));
    assertEquals(1, afterDropB.getIndexes().size());
    assertEquals("idx_a", afterDropB.getIndexes().get(0).getIndexName());

    // Explicit indexName on dropTableIndex with null request.indexName drops idx_a.
    DropTableIndexRequest nullNameDropReq = new DropTableIndexRequest().id(tableId);
    assertNotNull(namespaceClient.dropTableIndex(nullNameDropReq, "idx_a"));
    assertNull(nullNameDropReq.getIndexName());

    ListTableIndicesResponse afterDropA =
        namespaceClient.listTableIndices(new ListTableIndicesRequest().id(tableId));
    assertEquals(0, afterDropA.getIndexes().size());
  }

  @Test
  void testCreateVectorIndex() throws Exception {
    // Create table with vector data (256 rows with 8-dim vectors)
    byte[] tableData = createVectorTableData(256, 8);
    CreateTableRequest createReq = new CreateTableRequest().id(Arrays.asList("vector_table"));
    namespaceClient.createTable(createReq, tableData);

    // Create vector index using IVF_FLAT
    CreateTableIndexRequest createIndexReq =
        new CreateTableIndexRequest()
            .id(Arrays.asList("vector_table"))
            .column("vector")
            .indexType("IVF_FLAT")
            .name("vector_idx")
            .distanceType("l2");
    CreateTableIndexResponse response = namespaceClient.createTableIndex(createIndexReq);
    assertNotNull(response);

    // List indices to verify
    ListTableIndicesRequest listReq =
        new ListTableIndicesRequest().id(Arrays.asList("vector_table"));
    ListTableIndicesResponse listResp = namespaceClient.listTableIndices(listReq);
    assertNotNull(listResp);
    assertNotNull(listResp.getIndexes());
    assertEquals(1, listResp.getIndexes().size());
    assertEquals("vector_idx", listResp.getIndexes().get(0).getIndexName());
    assertTrue(listResp.getIndexes().get(0).getColumns().contains("vector"));
  }

  private byte[] createVectorTableData(int numRows, int dim) throws Exception {
    Schema schema =
        new Schema(
            Arrays.asList(
                new Field("id", FieldType.nullable(new ArrowType.Int(32, true)), null),
                new Field(
                    "vector",
                    FieldType.nullable(new ArrowType.FixedSizeList(dim)),
                    Arrays.asList(
                        new Field(
                            "item",
                            FieldType.nullable(
                                new ArrowType.FloatingPoint(
                                    org.apache.arrow.vector.types.FloatingPointPrecision.SINGLE)),
                            null)))));

    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      IntVector idVector = (IntVector) root.getVector("id");
      org.apache.arrow.vector.complex.FixedSizeListVector vectorCol =
          (org.apache.arrow.vector.complex.FixedSizeListVector) root.getVector("vector");
      org.apache.arrow.vector.Float4Vector itemsVector =
          (org.apache.arrow.vector.Float4Vector) vectorCol.getDataVector();

      idVector.allocateNew(numRows);
      vectorCol.allocateNew();
      itemsVector.allocateNew(numRows * dim);

      for (int i = 0; i < numRows; i++) {
        idVector.set(i, i);
        for (int j = 0; j < dim; j++) {
          itemsVector.set(i * dim + j, (float) (i * dim + j) * 0.01f);
        }
        vectorCol.setNotNull(i);
      }

      idVector.setValueCount(numRows);
      itemsVector.setValueCount(numRows * dim);
      vectorCol.setValueCount(numRows);
      root.setRowCount(numRows);

      ByteArrayOutputStream out = new ByteArrayOutputStream();
      try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
        writer.writeBatch();
      }
      return out.toByteArray();
    }
  }

  /** Holds one describeTable call until released, keeping a storage options refresh in flight. */
  private static class BlockingDescribeNamespace extends CustomNamespace {
    private final AtomicBoolean blockNext = new AtomicBoolean();
    private final CountDownLatch blocked = new CountDownLatch(1);
    private final CountDownLatch released = new CountDownLatch(1);

    BlockingDescribeNamespace(DirectoryNamespace inner) {
      super(inner);
    }

    void blockNextDescribe() {
      blockNext.set(true);
    }

    boolean awaitBlocked(long timeout, TimeUnit unit) throws InterruptedException {
      return blocked.await(timeout, unit);
    }

    void release() {
      released.countDown();
    }

    @Override
    public DescribeTableResponse describeTable(DescribeTableRequest request) {
      if (blockNext.compareAndSet(true, false)) {
        blocked.countDown();
        try {
          released.await();
        } catch (InterruptedException e) {
          Thread.currentThread().interrupt();
          throw new IllegalStateException("Interrupted while blocking describeTable", e);
        }
      }
      return super.describeTable(request);
    }
  }

  private static class VersionRejectingNamespace extends CustomNamespace {
    private final AtomicInteger describeTableCallCount = new AtomicInteger();

    VersionRejectingNamespace(DirectoryNamespace inner) {
      super(inner);
    }

    @Override
    public DescribeTableResponse describeTable(DescribeTableRequest request) {
      describeTableCallCount.incrementAndGet();
      assertNull(
          request.getVersion(),
          "Dataset version should be passed to dataset open, not describeTable");
      return super.describeTable(request);
    }

    int getDescribeTableCallCount() {
      return describeTableCallCount.get();
    }
  }

  @Test
  void testConcurrentCloseAndUse() throws Exception {
    // Readers and closers race on the native handle; readers must either succeed or report the
    // closed state, and double-close must not free the handle twice.
    ExecutorService pool = Executors.newFixedThreadPool(4);
    try {
      for (int round = 0; round < 50; round++) {
        DirectoryNamespace client = new DirectoryNamespace();
        Map<String, String> clientConfig = new HashMap<>();
        clientConfig.put("root", tempDir.resolve("concurrent_close_" + round).toString());
        client.initialize(clientConfig, allocator);

        CountDownLatch start = new CountDownLatch(1);
        List<Future<?>> futures = new ArrayList<>();
        for (int reader = 0; reader < 2; reader++) {
          futures.add(
              pool.submit(
                  () -> {
                    start.await();
                    try {
                      for (int i = 0; i < 20; i++) {
                        assertNotNull(client.listNamespaces(new ListNamespacesRequest()));
                        assertNotNull(
                            client.listTables(new ListTablesRequest().id(Collections.emptyList())));
                        assertNotNull(client.namespaceId());
                      }
                    } catch (IllegalStateException e) {
                      assertTrue(e.getMessage().contains("DirectoryNamespace not initialized"));
                    }
                    return null;
                  }));
        }
        for (int closer = 0; closer < 2; closer++) {
          futures.add(
              pool.submit(
                  () -> {
                    start.await();
                    client.close();
                    return null;
                  }));
        }
        start.countDown();
        for (Future<?> future : futures) {
          future.get(30, TimeUnit.SECONDS);
        }
        assertThrows(IllegalStateException.class, client::namespaceId);
        client.close();
      }
    } finally {
      pool.shutdownNow();
    }
  }

  @Test
  void testCloseBeforeNativeHandoff() throws Exception {
    List<String> tableId = Arrays.asList("workspace", "test_table");
    namespaceClient.createNamespace(new CreateNamespaceRequest().id(Arrays.asList("workspace")));
    namespaceClient.createTable(new CreateTableRequest().id(tableId), createTestTableData());

    // Dataset.open describes the table and then hands the namespace to native code. Closing in
    // between used to leave native code with a dangling handle and abort the JVM.
    DirectoryNamespace client =
        new DirectoryNamespace() {
          @Override
          public DescribeTableResponse describeTable(DescribeTableRequest request) {
            DescribeTableResponse response = super.describeTable(request);
            close();
            return response;
          }
        };
    Map<String, String> clientConfig = new HashMap<>();
    clientConfig.put("root", tempDir.toString());
    client.initialize(clientConfig, allocator);

    IllegalStateException e =
        assertThrows(
            IllegalStateException.class,
            () ->
                Dataset.open()
                    .allocator(allocator)
                    .namespaceClient(client)
                    .tableId(tableId)
                    .build());
    assertTrue(e.getMessage().contains("DirectoryNamespace not initialized"));

    // Fragment writes release their Arrow inputs on the error path, which must not swallow the
    // error for a closed namespace.
    try (ArrowStreamReader reader =
        new ArrowStreamReader(new ByteArrayInputStream(createTestTableData()), allocator)) {
      reader.loadNextBatch();
      IllegalStateException writeEx =
          assertThrows(
              IllegalStateException.class,
              () ->
                  Fragment.write()
                      .datasetUri(tempDir.resolve("unused").toString())
                      .allocator(allocator)
                      .data(reader.getVectorSchemaRoot())
                      .namespaceClient(client)
                      .tableId(tableId)
                      .execute());
      assertTrue(writeEx.getMessage().contains("DirectoryNamespace not initialized"));
    }

    // An open namespace still hands over a working client.
    try (Dataset dataset =
        Dataset.open()
            .allocator(allocator)
            .namespaceClient(innerNamespaceClient)
            .tableId(tableId)
            .build()) {
      assertEquals(3, dataset.countRows());
    }
  }

  @Test
  void testLifecycleCallsFromCallbackFailFast() {
    // Rust DirectoryNamespace does not invoke DynamicContextProvider yet, so acquire the read
    // lock via withNativeHandle to simulate a callback running inside a native operation.
    Map<String, String> clientConfig = new HashMap<>();
    clientConfig.put("root", tempDir.resolve("callback_reentrancy").toString());
    DirectoryNamespace client = new DirectoryNamespace();
    client.initialize(clientConfig, allocator);
    List<String> rejections = new CopyOnWriteArrayList<>();

    client.withNativeHandle(
        handle -> {
          try {
            client.close();
          } catch (IllegalStateException e) {
            rejections.add(e.getMessage());
          }
          try {
            client.initialize(clientConfig, allocator);
          } catch (IllegalStateException e) {
            rejections.add(e.getMessage());
          }
          return null;
        });

    assertEquals(2, rejections.size());
    assertTrue(rejections.get(0).contains("cannot be closed from a callback"));
    assertTrue(rejections.get(1).contains("cannot be initialized from a callback"));

    // Outside the read lock the namespace closes normally and double-close is a no-op.
    client.close();
    assertThrows(IllegalStateException.class, client::namespaceId);
    assertDoesNotThrow(client::close);
  }

  @Test
  void testWriteDatasetBuilderEmptySchemaManagedVersioningCreateAndOverwrite(
      @TempDir Path managedDir) throws Exception {
    List<String> tableId = Collections.singletonList("empty_managed");
    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));
    Schema newSchema =
        new Schema(
            Arrays.asList(
                Field.nullable("id", new ArrowType.Int(32, true)),
                Field.nullable("name", new ArrowType.Utf8())));

    try (DirectoryNamespace ns = createManagedVersioningNamespace(managedDir)) {
      LanceNamespace client = wrapNamespace(ns);
      try (Dataset created =
          Dataset.write()
              .schema(schema)
              .namespaceClient(client)
              .tableId(tableId)
              .mode(WriteParams.WriteMode.CREATE)
              .execute()) {
        assertEquals(1, created.version());
        assertEquals(0, created.countRows());
        assertEquals(schema, created.getSchema());
      }

      ListTableVersionsResponse v1List =
          client.listTableVersions(new ListTableVersionsRequest().id(tableId));
      assertTrue(
          v1List.getVersions().stream().anyMatch(v -> Long.valueOf(1L).equals(v.getVersion())),
          "Expected version 1 in listTableVersions after schema-only CREATE");
      assertEquals(1, getCreateTableVersionCount(ns));

      try (Dataset reopened = Dataset.open().namespaceClient(client).tableId(tableId).build()) {
        assertEquals(1, reopened.version());
        assertEquals(0, reopened.countRows());
        assertEquals(schema, reopened.getSchema());
      }

      try (Dataset overwritten =
          Dataset.write()
              .schema(newSchema)
              .namespaceClient(client)
              .tableId(tableId)
              .mode(WriteParams.WriteMode.OVERWRITE)
              .execute()) {
        assertEquals(2, overwritten.version());
        assertEquals(0, overwritten.countRows());
        assertEquals(newSchema, overwritten.getSchema());
      }

      ListTableVersionsResponse v2List =
          client.listTableVersions(new ListTableVersionsRequest().id(tableId));
      assertTrue(
          v2List.getVersions().stream().anyMatch(v -> Long.valueOf(2L).equals(v.getVersion())),
          "Expected version 2 in listTableVersions after schema-only OVERWRITE");
      assertEquals(2, getCreateTableVersionCount(ns));

      try (Dataset reopened = Dataset.open().namespaceClient(client).tableId(tableId).build()) {
        assertEquals(2, reopened.version());
        assertEquals(0, reopened.countRows());
        assertEquals(newSchema, reopened.getSchema());
      }
    }
  }

  @Test
  void testWriteDatasetBuilderEmptySchemaCredentialRefresh(@TempDir Path vendingDir)
      throws Exception {
    Map<String, String> config = new HashMap<>();
    config.put("root", vendingDir.toString());
    config.put("vend_input_storage_options", "true");
    config.put("vend_input_storage_options_refresh_interval_millis", "1");
    config.put("storage.refresh_offset_millis", "1000");
    config.put("ops_metrics_enabled", "true");

    List<String> tableId = Collections.singletonList("empty_vending");
    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));

    try (DirectoryNamespace vendingNs = new DirectoryNamespace()) {
      vendingNs.initialize(config, allocator);
      LanceNamespace client = wrapNamespace(vendingNs);
      try (Dataset dataset =
          Dataset.write()
              .schema(schema)
              .namespaceClient(client)
              .tableId(tableId)
              .mode(WriteParams.WriteMode.CREATE)
              .execute()) {
        long describeBefore = vendingNs.retrieveOpsMetrics().getOrDefault("describe_table", 0L);

        Map<String, String> firstOptions = dataset.getLatestStorageOptions();
        assertNotNull(firstOptions);
        assertTrue(firstOptions.containsKey("expires_at_millis"));
        long firstExpiry = Long.parseLong(firstOptions.get("expires_at_millis"));
        long describeAfterFirst = vendingNs.retrieveOpsMetrics().getOrDefault("describe_table", 0L);
        assertTrue(
            describeAfterFirst > describeBefore,
            "Expected describe_table to be called when refreshing storage options");

        Thread.sleep(10);
        Map<String, String> secondOptions = dataset.getLatestStorageOptions();
        assertNotNull(secondOptions);
        assertTrue(secondOptions.containsKey("expires_at_millis"));
        long secondExpiry = Long.parseLong(secondOptions.get("expires_at_millis"));
        long describeAfterSecond =
            vendingNs.retrieveOpsMetrics().getOrDefault("describe_table", 0L);
        assertTrue(describeAfterSecond > describeAfterFirst);
        assertTrue(secondExpiry > firstExpiry);
      }
    }
  }

  @Test
  void testDatasetBuildersRequestVendedCredentials() throws Exception {
    // The spec lets a namespace return credentials only when vendCredentials is true.
    List<Boolean> requested = new ArrayList<>();
    CustomNamespace client =
        new CustomNamespace(innerNamespaceClient) {
          private Map<String, String> vend(Boolean vendCredentials) {
            requested.add(vendCredentials);
            return Boolean.TRUE.equals(vendCredentials)
                ? Collections.singletonMap("test_credential", "vended")
                : null;
          }

          @Override
          public DeclareTableResponse declareTable(DeclareTableRequest request) {
            DeclareTableResponse response = super.declareTable(request);
            response.setStorageOptions(vend(request.getVendCredentials()));
            return response;
          }

          @Override
          public DescribeTableResponse describeTable(DescribeTableRequest request) {
            DescribeTableResponse response = super.describeTable(request);
            response.setStorageOptions(vend(request.getVendCredentials()));
            return response;
          }
        };
    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));

    for (boolean ignored : new boolean[] {false, true}) {
      List<String> tableId = Collections.singletonList("vend_" + ignored);
      for (WriteParams.WriteMode mode :
          Arrays.asList(
              WriteParams.WriteMode.CREATE,
              WriteParams.WriteMode.APPEND,
              WriteParams.WriteMode.OVERWRITE)) {
        requested.clear();
        try (Dataset dataset =
            Dataset.write()
                .schema(schema)
                .namespaceClient(client)
                .tableId(tableId)
                .mode(mode)
                .ignoreNamespaceStorageOptions(ignored)
                .execute()) {
          assertEquals(ignored ? null : true, requested.get(0), mode.name());
          Map<String, String> options = dataset.getLatestStorageOptions();
          if (ignored) {
            assertNull(options, mode.name());
          } else {
            assertNotNull(options, mode.name());
            assertEquals("vended", options.get("test_credential"), mode.name());
          }
        }
      }

      requested.clear();
      try (Dataset dataset =
          Dataset.open().allocator(allocator).namespaceClient(client).tableId(tableId).build()) {
        assertEquals(
            Collections.singletonMap("test_credential", "vended"),
            dataset.getInitialStorageOptions());
        // One request is enough: nothing had to be fetched again.
        assertEquals(Collections.singletonList(true), requested);
      }
    }
  }

  @Test
  void testWriteDatasetBuilderIgnoreNamespaceStorageOptionsWithManagedVersioning(
      @TempDir Path managedVendingDir) throws Exception {
    Map<String, String> config = new HashMap<>();
    config.put("root", managedVendingDir.toString());
    config.put("table_version_tracking_enabled", "true");
    config.put("manifest_enabled", "true");
    config.put("vend_input_storage_options", "true");
    config.put("vend_input_storage_options_refresh_interval_millis", "1");
    config.put("storage.refresh_offset_millis", "1000");
    config.put("storage.namespace_marker", "from_namespace");
    config.put("ops_metrics_enabled", "true");

    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));
    Schema newSchema =
        new Schema(
            Arrays.asList(
                Field.nullable("id", new ArrowType.Int(32, true)),
                Field.nullable("name", new ArrowType.Utf8())));

    try (DirectoryNamespace ns = new DirectoryNamespace()) {
      ns.initialize(config, allocator);
      LanceNamespace client = wrapNamespace(ns);

      // 1. Schema-only CREATE with ignoreNamespaceStorageOptions(true) and no explicit options.
      List<String> emptyTableId = Collections.singletonList("empty_ignore_opts");
      try (Dataset dataset =
          Dataset.write()
              .schema(schema)
              .namespaceClient(client)
              .tableId(emptyTableId)
              .mode(WriteParams.WriteMode.CREATE)
              .ignoreNamespaceStorageOptions(true)
              .execute()) {
        assertEquals(1, dataset.version());
        assertEquals(0, dataset.countRows());
        assertEquals(1, getCreateTableVersionCount(ns));
        assertEquals(0L, ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L));
        assertNull(dataset.getInitialStorageOptions());
        assertNull(dataset.getLatestStorageOptions());
        assertEquals(0L, ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L));
      }

      // 2. Schema-only OVERWRITE with ignoreNamespaceStorageOptions(true) and no explicit options.
      long describeBeforeOverwrite = ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L);
      try (Dataset overwritten =
          Dataset.write()
              .schema(newSchema)
              .namespaceClient(client)
              .tableId(emptyTableId)
              .mode(WriteParams.WriteMode.OVERWRITE)
              .ignoreNamespaceStorageOptions(true)
              .execute()) {
        assertEquals(2, overwritten.version());
        assertEquals(2, getCreateTableVersionCount(ns));
        assertEquals(
            describeBeforeOverwrite + 1L,
            ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L));
        assertNull(overwritten.getInitialStorageOptions());
        assertNull(overwritten.getLatestStorageOptions());
        assertEquals(
            describeBeforeOverwrite + 1L,
            ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L));
      }

      // 3. Schema-only CREATE with ignoreNamespaceStorageOptions(true) and explicit caller options.
      List<String> callerOptsTableId = Collections.singletonList("empty_ignore_with_caller_opts");
      Map<String, String> callerOpts = Collections.singletonMap("caller_key", "caller_val");
      long describeBeforeCallerOpts = ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L);
      try (Dataset dataset =
          Dataset.write()
              .schema(schema)
              .namespaceClient(client)
              .tableId(callerOptsTableId)
              .mode(WriteParams.WriteMode.CREATE)
              .storageOptions(callerOpts)
              .ignoreNamespaceStorageOptions(true)
              .execute()) {
        assertEquals(3, getCreateTableVersionCount(ns));
        assertEquals(
            describeBeforeCallerOpts, ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L));
        assertEquals(callerOpts, dataset.getInitialStorageOptions());
        assertEquals(callerOpts, dataset.getLatestStorageOptions());
        assertEquals(
            describeBeforeCallerOpts, ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L));
      }

      // 4. Reader CREATE with ignoreNamespaceStorageOptions(true) and no explicit options.
      List<String> readerTableId = Collections.singletonList("reader_ignore_opts");
      long describeBeforeReader = ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L);
      try (ArrowStreamReader reader =
              new ArrowStreamReader(new ByteArrayInputStream(createTestTableData()), allocator);
          Dataset dataset =
              Dataset.write()
                  .reader(reader)
                  .namespaceClient(client)
                  .tableId(readerTableId)
                  .mode(WriteParams.WriteMode.CREATE)
                  .ignoreNamespaceStorageOptions(true)
                  .execute()) {
        assertEquals(1, dataset.version());
        assertEquals(3, dataset.countRows());
        assertEquals(4, getCreateTableVersionCount(ns));
        assertEquals(
            describeBeforeReader, ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L));
        assertNull(dataset.getInitialStorageOptions());
        assertNull(dataset.getLatestStorageOptions());
        assertEquals(
            describeBeforeReader, ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L));
      }

      // 5. Control: default ignoreNamespaceStorageOptions(false) keeps credential refresh enabled.
      List<String> keepOptsTableId = Collections.singletonList("empty_keep_opts");
      long describeBeforeKeep = ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L);
      try (Dataset dataset =
          Dataset.write()
              .schema(schema)
              .namespaceClient(client)
              .tableId(keepOptsTableId)
              .mode(WriteParams.WriteMode.CREATE)
              .execute()) {
        assertEquals(5, getCreateTableVersionCount(ns));
        Map<String, String> latest = dataset.getLatestStorageOptions();
        assertNotNull(latest);
        assertEquals("from_namespace", latest.get("namespace_marker"));
        assertTrue(latest.containsKey("expires_at_millis"));
        assertTrue(ns.retrieveOpsMetrics().getOrDefault("describe_table", 0L) > describeBeforeKeep);
      }
    }
  }

  @Test
  void testWriteDatasetBuilderManagedVersioningRefreshWithoutInitialOptions(@TempDir Path root)
      throws Exception {
    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));

    Map<String, String> managedConfig = new HashMap<>();
    managedConfig.put("root", root.toString());
    managedConfig.put("table_version_tracking_enabled", "true");
    managedConfig.put("manifest_enabled", "true");
    managedConfig.put("vend_input_storage_options", "true");
    managedConfig.put("storage.namespace_marker", "refreshed");

    try (DirectoryNamespace ns = new DirectoryNamespace()) {
      ns.initialize(managedConfig, allocator);
      for (String mode : Arrays.asList("empty", "ignored", "absent")) {
        boolean ignored = "ignored".equals(mode);
        CustomNamespace client =
            new CustomNamespace(ns) {
              @Override
              public DeclareTableResponse declareTable(DeclareTableRequest request) {
                DeclareTableResponse response = super.declareTable(request);
                assertTrue(Boolean.TRUE.equals(response.getManagedVersioning()));
                response.setStorageOptions("empty".equals(mode) ? Collections.emptyMap() : null);
                return response;
              }
            };

        try (ArrowStreamReader reader =
                new ArrowStreamReader(new ByteArrayInputStream(createTestTableData()), allocator);
            Dataset dataset =
                Dataset.write()
                    .reader(reader)
                    .namespaceClient(client)
                    .tableId(Collections.singletonList("reader_" + mode))
                    .mode(WriteParams.WriteMode.CREATE)
                    .ignoreNamespaceStorageOptions(ignored)
                    .execute()) {
          assertEquals(3, dataset.countRows());
          Map<String, String> options = dataset.getLatestStorageOptions();
          if (ignored) {
            assertNull(options, mode);
          } else {
            assertNotNull(options, mode);
            assertEquals("refreshed", options.get("namespace_marker"), mode);
          }
        }

        try (Dataset dataset =
            Dataset.write()
                .schema(schema)
                .namespaceClient(client)
                .tableId(Collections.singletonList("schema_" + mode))
                .mode(WriteParams.WriteMode.CREATE)
                .ignoreNamespaceStorageOptions(ignored)
                .execute()) {
          assertEquals(1, dataset.version());
          assertEquals(0, dataset.countRows());
          Map<String, String> options = dataset.getLatestStorageOptions();
          if (ignored) {
            assertNull(options, mode);
          } else {
            assertNotNull(options, mode);
            assertEquals("refreshed", options.get("namespace_marker"), mode);
          }
        }
      }
    }

    Map<String, String> unmanagedConfig = new HashMap<>();
    unmanagedConfig.put("root", root.resolve("unmanaged").toString());
    unmanagedConfig.put("table_version_tracking_enabled", "false");
    unmanagedConfig.put("manifest_enabled", "true");
    unmanagedConfig.put("vend_input_storage_options", "true");
    unmanagedConfig.put("storage.namespace_marker", "refreshed");

    try (DirectoryNamespace ns = new DirectoryNamespace()) {
      ns.initialize(unmanagedConfig, allocator);
      CustomNamespace client =
          new CustomNamespace(ns) {
            @Override
            public DeclareTableResponse declareTable(DeclareTableRequest request) {
              DeclareTableResponse response = super.declareTable(request);
              assertFalse(Boolean.TRUE.equals(response.getManagedVersioning()));
              response.setStorageOptions(null);
              return response;
            }
          };

      try (ArrowStreamReader reader =
              new ArrowStreamReader(new ByteArrayInputStream(createTestTableData()), allocator);
          Dataset dataset =
              Dataset.write()
                  .reader(reader)
                  .namespaceClient(client)
                  .tableId(Collections.singletonList("reader_unmanaged_absent"))
                  .mode(WriteParams.WriteMode.CREATE)
                  .execute()) {
        assertEquals(3, dataset.countRows());
        assertNull(dataset.getLatestStorageOptions());
      }
    }
  }
}
