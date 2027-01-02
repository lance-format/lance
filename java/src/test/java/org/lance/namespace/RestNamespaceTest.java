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

import org.lance.Dataset;
import org.lance.Fragment;
import org.lance.WriteParams;
import org.lance.namespace.errors.InvalidInputException;
import org.lance.namespace.errors.TableBranchAlreadyExistsException;
import org.lance.namespace.errors.TableBranchNotFoundException;
import org.lance.namespace.model.AddColumnsEntry;
import org.lance.namespace.model.AlterColumnsEntry;
import org.lance.namespace.model.AlterTableAddColumnsRequest;
import org.lance.namespace.model.AlterTableAlterColumnsRequest;
import org.lance.namespace.model.BatchCommitTablesRequest;
import org.lance.namespace.model.BatchCommitTablesResponse;
import org.lance.namespace.model.BatchCreateTableVersionsRequest;
import org.lance.namespace.model.BatchCreateTableVersionsResponse;
import org.lance.namespace.model.BranchContents;
import org.lance.namespace.model.CommitTableOperation;
import org.lance.namespace.model.CreateMaterializedViewRequest;
import org.lance.namespace.model.CreateNamespaceRequest;
import org.lance.namespace.model.CreateNamespaceResponse;
import org.lance.namespace.model.CreateTableBranchRequest;
import org.lance.namespace.model.CreateTableIndexRequest;
import org.lance.namespace.model.CreateTableRequest;
import org.lance.namespace.model.CreateTableResponse;
import org.lance.namespace.model.CreateTableVersionEntry;
import org.lance.namespace.model.DeclareTableRequest;
import org.lance.namespace.model.DeleteTableBranchRequest;
import org.lance.namespace.model.DescribeNamespaceRequest;
import org.lance.namespace.model.DescribeNamespaceResponse;
import org.lance.namespace.model.DescribeTableIndexStatsRequest;
import org.lance.namespace.model.DescribeTableIndexStatsResponse;
import org.lance.namespace.model.DescribeTableRequest;
import org.lance.namespace.model.DescribeTableResponse;
import org.lance.namespace.model.DropNamespaceRequest;
import org.lance.namespace.model.DropNamespaceResponse;
import org.lance.namespace.model.DropTableIndexRequest;
import org.lance.namespace.model.DropTableIndexResponse;
import org.lance.namespace.model.DropTableRequest;
import org.lance.namespace.model.DropTableResponse;
import org.lance.namespace.model.InsertIntoTableRequest;
import org.lance.namespace.model.InsertIntoTableResponse;
import org.lance.namespace.model.JsonArrowField;
import org.lance.namespace.model.ListNamespacesRequest;
import org.lance.namespace.model.ListNamespacesResponse;
import org.lance.namespace.model.ListTableBranchesRequest;
import org.lance.namespace.model.ListTableBranchesResponse;
import org.lance.namespace.model.ListTableIndicesRequest;
import org.lance.namespace.model.ListTableIndicesResponse;
import org.lance.namespace.model.ListTableVersionsRequest;
import org.lance.namespace.model.ListTableVersionsResponse;
import org.lance.namespace.model.ListTablesRequest;
import org.lance.namespace.model.ListTablesResponse;
import org.lance.namespace.model.MaterializedViewUdtfEntry;
import org.lance.namespace.model.MergeInsertIntoTableRequest;
import org.lance.namespace.model.MergeInsertIntoTableResponse;
import org.lance.namespace.model.NamespaceExistsRequest;
import org.lance.namespace.model.QueryTableRequest;
import org.lance.namespace.model.QueryTableRequestVector;
import org.lance.namespace.model.RenameTableRequest;
import org.lance.namespace.model.RenameTableResponse;
import org.lance.namespace.model.TableExistsRequest;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.DecimalVector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.complex.StructVector;
import org.apache.arrow.vector.ipc.ArrowFileReader;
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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.OutputStream;
import java.math.BigDecimal;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for RestNamespace implementation using RestAdapter with DirectoryNamespace backend.
 *
 * <p>This mirrors DirectoryNamespaceTest to ensure parity between DirectoryNamespace and
 * RestNamespace implementations.
 */
public class RestNamespaceTest {
  @TempDir Path tempDir;

  private BufferAllocator allocator;
  private RestAdapter adapter;
  private RestNamespace namespace;
  private int port;

  @BeforeEach
  void setUp() {
    allocator = new RootAllocator(Long.MAX_VALUE);

    // Create backend configuration for DirectoryNamespace
    Map<String, String> backendConfig = new HashMap<>();
    backendConfig.put("root", tempDir.toString());

    // Create and start REST adapter (port 0 lets OS assign available port)
    adapter = new RestAdapter("dir", backendConfig, "127.0.0.1", 0);
    adapter.start();
    port = adapter.getPort();

    // Create REST namespace client
    namespace = new RestNamespace();
    Map<String, String> clientConfig = new HashMap<>();
    clientConfig.put("uri", "http://127.0.0.1:" + port);
    namespace.initialize(clientConfig, allocator);
  }

  @AfterEach
  void tearDown() {
    if (namespace != null) {
      namespace.close();
    }
    if (adapter != null) {
      adapter.close();
    }
    if (allocator != null) {
      allocator.close();
    }
  }

  private byte[] createTestTableData() throws Exception {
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
    String namespaceId = namespace.namespaceId();
    assertNotNull(namespaceId);
    assertTrue(namespaceId.contains("RestNamespace"));
  }

  @Test
  void testConcurrentInitialize() throws Exception {
    Map<String, String> clientConfig = Map.of("uri", "http://127.0.0.1:" + port);
    CyclicBarrier start = new CyclicBarrier(2);
    ExecutorService executor = Executors.newFixedThreadPool(2);
    try (RestNamespace client = new RestNamespace()) {
      Callable<Boolean> initialize =
          () -> {
            start.await(5, TimeUnit.SECONDS);
            try {
              client.initialize(clientConfig, allocator);
              return true;
            } catch (IllegalStateException e) {
              assertEquals("RestNamespace already initialized", e.getMessage());
              return false;
            }
          };
      Future<Boolean> first = executor.submit(initialize);
      Future<Boolean> second = executor.submit(initialize);
      assertNotEquals(
          first.get(10, TimeUnit.SECONDS),
          second.get(10, TimeUnit.SECONDS),
          "Exactly one initialize call must succeed");
      assertNotNull(client.namespaceId());
    } finally {
      executor.shutdownNow();
    }
  }

  @Test
  void testCreateAndListNamespaces() {
    // Create a namespace
    CreateNamespaceRequest createReq = new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    CreateNamespaceResponse createResp = namespace.createNamespace(createReq);
    assertNotNull(createResp);

    // List namespaces
    ListNamespacesRequest listReq = new ListNamespacesRequest();
    ListNamespacesResponse listResp = namespace.listNamespaces(listReq);
    assertNotNull(listResp);
    assertNotNull(listResp.getNamespaces());
    assertTrue(listResp.getNamespaces().contains("workspace"));
  }

  @Test
  void testDescribeNamespace() {
    // Create a namespace
    CreateNamespaceRequest createReq = new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespace.createNamespace(createReq);

    // Describe namespace
    DescribeNamespaceRequest descReq =
        new DescribeNamespaceRequest().id(Arrays.asList("workspace"));
    DescribeNamespaceResponse descResp = namespace.describeNamespace(descReq);
    assertNotNull(descResp);
    assertNotNull(descResp.getProperties());
  }

  @Test
  void testNamespaceExists() {
    // Create a namespace
    CreateNamespaceRequest createReq = new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespace.createNamespace(createReq);

    // Check existence
    NamespaceExistsRequest existsReq = new NamespaceExistsRequest().id(Arrays.asList("workspace"));
    assertDoesNotThrow(() -> namespace.namespaceExists(existsReq));

    // Check non-existent namespace
    NamespaceExistsRequest notExistsReq =
        new NamespaceExistsRequest().id(Arrays.asList("nonexistent"));
    assertThrows(RuntimeException.class, () -> namespace.namespaceExists(notExistsReq));
  }

  @Test
  void testDropNamespace() {
    // Create a namespace
    CreateNamespaceRequest createReq = new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespace.createNamespace(createReq);

    // Drop namespace
    DropNamespaceRequest dropReq = new DropNamespaceRequest().id(Arrays.asList("workspace"));
    DropNamespaceResponse dropResp = namespace.dropNamespace(dropReq);
    assertNotNull(dropResp);

    // Verify it's gone
    NamespaceExistsRequest existsReq = new NamespaceExistsRequest().id(Arrays.asList("workspace"));
    assertThrows(RuntimeException.class, () -> namespace.namespaceExists(existsReq));
  }

  @Test
  void testCreateTable() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespace.createNamespace(createNsReq);

    // Create table with data
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    CreateTableResponse createResp = namespace.createTable(createReq, tableData);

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
    namespace.createNamespace(createNsReq);

    // Create a table
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespace.createTable(createReq, tableData);

    // List tables
    ListTablesRequest listReq = new ListTablesRequest().id(Arrays.asList("workspace"));
    ListTablesResponse listResp = namespace.listTables(listReq);

    assertNotNull(listResp);
    assertNotNull(listResp.getTables());
    assertTrue(listResp.getTables().contains("test_table"));
  }

  @Test
  void testDescribeTable() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespace.createNamespace(createNsReq);

    // Create a table
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespace.createTable(createReq, tableData);

    // Describe table
    DescribeTableRequest descReq =
        new DescribeTableRequest().id(Arrays.asList("workspace", "test_table"));
    DescribeTableResponse descResp = namespace.describeTable(descReq);

    assertNotNull(descResp);
    assertNotNull(descResp.getLocation());
    assertTrue(descResp.getLocation().contains("test_table"));
  }

  @Test
  void testTableExists() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespace.createNamespace(createNsReq);

    // Create a table
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespace.createTable(createReq, tableData);

    // Check existence
    TableExistsRequest existsReq =
        new TableExistsRequest().id(Arrays.asList("workspace", "test_table"));
    assertDoesNotThrow(() -> namespace.tableExists(existsReq));

    // Check non-existent table
    TableExistsRequest notExistsReq =
        new TableExistsRequest().id(Arrays.asList("workspace", "nonexistent"));
    assertThrows(RuntimeException.class, () -> namespace.tableExists(notExistsReq));
  }

  @Test
  void testDropTable() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespace.createNamespace(createNsReq);

    // Create a table
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespace.createTable(createReq, tableData);

    // Drop table
    DropTableRequest dropReq = new DropTableRequest().id(Arrays.asList("workspace", "test_table"));
    DropTableResponse dropResp = namespace.dropTable(dropReq);
    assertNotNull(dropResp);

    // Verify it's gone
    TableExistsRequest existsReq =
        new TableExistsRequest().id(Arrays.asList("workspace", "test_table"));
    assertThrows(RuntimeException.class, () -> namespace.tableExists(existsReq));
  }

  @ParameterizedTest
  @ValueSource(strings = {"dir", "rest"})
  void testAddAndAlterColumns(String impl) throws Exception {
    List<String> tableId = Arrays.asList("test_table");
    namespace.createTable(new CreateTableRequest().id(tableId), createTestTableData());

    // "dir" opens the directory the adapter serves; "rest" goes through HTTP.
    try (DirectoryNamespace directory = new DirectoryNamespace()) {
      directory.initialize(Map.of("root", tempDir.toString()), allocator);
      LanceNamespace client = impl.equals("dir") ? directory : namespace;

      client.alterTableAddColumns(
          new AlterTableAddColumnsRequest()
              .id(tableId)
              .addNewColumnsItem(new AddColumnsEntry().name("doubled").expression("id * 2")));
      // Each entry leaves the other nullable fields unset, so both states are covered.
      client.alterTableAlterColumns(
          new AlterTableAlterColumnsRequest()
              .id(tableId)
              .addAlterationsItem(new AlterColumnsEntry().path("name").rename("full_name"))
              .addAlterationsItem(new AlterColumnsEntry().path("doubled").nullable(false)));

      Map<String, Boolean> nullableByName = new HashMap<>();
      for (JsonArrowField field :
          client
              .describeTable(new DescribeTableRequest().id(tableId).loadDetailedMetadata(true))
              .getSchema()
              .getFields()) {
        nullableByName.put(field.getName(), field.getNullable());
      }
      assertEquals(
          Map.of("id", true, "full_name", true, "age", true, "doubled", false), nullableByName);
    }
  }

  @Test
  void testCreateMaterializedViewNullableFields() throws Exception {
    // No Lance backend implements materialized views, so a stub server answers the request.
    byte[] answer = "{\"version\":1,\"job_id\":\"job-1\"}".getBytes(StandardCharsets.UTF_8);
    List<JsonNode> received = new CopyOnWriteArrayList<>();
    ObjectMapper mapper = new ObjectMapper();
    HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
    server.createContext(
        "/v1/materialized_view/",
        exchange -> {
          try {
            received.add(mapper.readTree(exchange.getRequestBody()));
            exchange.getResponseHeaders().set("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, answer.length);
            exchange.getResponseBody().write(answer);
          } finally {
            exchange.close();
          }
        });
    server.start();

    CreateMaterializedViewRequest request =
        new CreateMaterializedViewRequest()
            .id(Arrays.asList("view"))
            .kind(CreateMaterializedViewRequest.KindEnum.QUERY)
            .sourceQuery("query")
            .outputSchema("schema")
            .autoRefresh(true);
    try (RestNamespace client = new RestNamespace();
        DirectoryNamespace directory = new DirectoryNamespace()) {
      client.initialize(
          Map.of("uri", "http://127.0.0.1:" + server.getAddress().getPort()), allocator);
      assertEquals("job-1", client.createMaterializedView(request).getJobId());
      assertFalse(received.get(0).has("udtf_spec"));
      assertTrue(received.get(0).get("auto_refresh").asBoolean());

      // A set value, an explicit null and an unset field must stay distinct on the wire.
      client.createMaterializedView(
          request
              .kind(CreateMaterializedViewRequest.KindEnum.UDTF)
              .udtfSpec(
                  new MaterializedViewUdtfEntry()
                      .kind(MaterializedViewUdtfEntry.KindEnum.UDTF)
                      .udtf("udtf")
                      .udtfSha("sha")
                      .udtfName("name")
                      .udtfVersion("1")
                      .partitionBy("region")
                      .manifest(null)));
      JsonNode spec = received.get(1).get("udtf_spec");
      assertEquals("region", spec.get("partition_by").asText());
      assertTrue(spec.get("manifest").isNull());
      assertFalse(spec.has("num_cpus"));

      // The directory backend has no materialized views, but the request must still parse.
      directory.initialize(Map.of("root", tempDir.toString()), allocator);
      RuntimeException e =
          assertThrows(RuntimeException.class, () -> directory.createMaterializedView(request));
      assertTrue(e.getMessage().contains("create_materialized_view not implemented"));
    } finally {
      server.stop(0);
    }
  }

  @Test
  void testRenameTable() throws Exception {
    // Create parent namespace
    CreateNamespaceRequest createNsReq =
        new CreateNamespaceRequest().id(Arrays.asList("workspace"));
    namespace.createNamespace(createNsReq);

    // Create a table
    byte[] tableData = createTestTableData();
    CreateTableRequest createReq =
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table"));
    namespace.createTable(createReq, tableData);

    // Rename the table
    RenameTableRequest renameReq =
        new RenameTableRequest()
            .id(Arrays.asList("workspace", "test_table"))
            .newNamespaceId(Arrays.asList("workspace"))
            .newTableName("test_table_renamed");

    RenameTableResponse renameRes = namespace.renameTable(renameReq);
    assertNotNull(renameRes);

    // Verify table with old name no longer exists
    TableExistsRequest oldExistsReq =
        new TableExistsRequest().id(Arrays.asList("workspace", "test_table"));
    assertThrows(RuntimeException.class, () -> namespace.tableExists(oldExistsReq));

    // Verify table with new name exists
    TableExistsRequest existsReq =
        new TableExistsRequest().id(Arrays.asList("workspace", "test_table_renamed"));
    assertDoesNotThrow(() -> namespace.tableExists(existsReq));
  }

  @ParameterizedTest
  @ValueSource(strings = {"dir", "rest"})
  void testTableBranchOperations(String impl) throws Exception {
    List<String> tableId = Arrays.asList("test_table");
    namespace.createTable(new CreateTableRequest().id(tableId), createTestTableData());

    // "dir" opens the directory the adapter serves; "rest" goes through HTTP.
    try (DirectoryNamespace directory = new DirectoryNamespace()) {
      directory.initialize(Map.of("root", tempDir.toString()), allocator);
      LanceNamespace client = impl.equals("dir") ? directory : namespace;

      client.createTableBranch(
          new CreateTableBranchRequest().id(tableId).name("dev").fromVersion(1L));
      client.createTableBranch(
          new CreateTableBranchRequest().id(tableId).name("child").fromBranch("dev"));

      Map<String, BranchContents> branches =
          client.listTableBranches(new ListTableBranchesRequest().id(tableId)).getBranches();
      assertEquals(Set.of("dev", "child"), branches.keySet());
      assertNull(branches.get("dev").getParentBranch());
      assertEquals(Long.valueOf(1), branches.get("dev").getParentVersion());
      assertEquals("dev", branches.get("child").getParentBranch());

      ListTableBranchesResponse firstPage =
          client.listTableBranches(new ListTableBranchesRequest().id(tableId).limit(1));
      assertEquals(1, firstPage.getBranches().size());
      assertNotNull(firstPage.getPageToken());
      ListTableBranchesResponse secondPage =
          client.listTableBranches(
              new ListTableBranchesRequest()
                  .id(tableId)
                  .limit(1)
                  .pageToken(firstPage.getPageToken()));
      Set<String> paged = new HashSet<>(firstPage.getBranches().keySet());
      paged.addAll(secondPage.getBranches().keySet());
      assertEquals(branches.keySet(), paged);
      assertNull(secondPage.getPageToken());

      assertThrows(
          TableBranchAlreadyExistsException.class,
          () -> client.createTableBranch(new CreateTableBranchRequest().id(tableId).name("dev")));
      assertThrows(
          InvalidInputException.class,
          () ->
              client.createTableBranch(
                  new CreateTableBranchRequest().id(tableId).name("orphan").fromBranch("missing")));

      DeleteTableBranchRequest deleteChild =
          new DeleteTableBranchRequest().id(tableId).name("child");
      client.deleteTableBranch(deleteChild);
      assertEquals(
          Set.of("dev"),
          client
              .listTableBranches(new ListTableBranchesRequest().id(tableId))
              .getBranches()
              .keySet());
      assertThrows(TableBranchNotFoundException.class, () -> client.deleteTableBranch(deleteChild));
    }
  }

  @Test
  void testBatchOperationsReachTheServer() throws Exception {
    // No Lance backend implements the batch operations, so a stub server answers them.
    Map<String, String> answers =
        Map.of(
            "/v1/table/version/batch-create",
            "{\"transaction_id\":\"txn-1\","
                + "\"versions\":[{\"version\":2,\"manifest_path\":\"final\"}]}",
            "/v1/table/batch-commit",
            "{\"transaction_id\":\"txn-2\","
                + "\"results\":[{\"declare_table\":{\"location\":\"loc\"}}]}");
    Map<String, JsonNode> requests = new ConcurrentHashMap<>();
    ObjectMapper mapper = new ObjectMapper();
    HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
    server.createContext(
        "/",
        exchange -> {
          try {
            String path = exchange.getRequestURI().getPath();
            requests.put(path, mapper.readTree(exchange.getRequestBody()));
            byte[] answer = answers.getOrDefault(path, "{}").getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().set("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, answer.length);
            exchange.getResponseBody().write(answer);
          } finally {
            exchange.close();
          }
        });
    server.start();
    try (RestNamespace client = new RestNamespace()) {
      client.initialize(
          Map.of("uri", "http://127.0.0.1:" + server.getAddress().getPort()), allocator);
      List<String> tableId = Arrays.asList("workspace", "test_table");

      BatchCreateTableVersionsResponse created =
          client.batchCreateTableVersions(
              new BatchCreateTableVersionsRequest()
                  .addEntriesItem(
                      new CreateTableVersionEntry()
                          .id(tableId)
                          .version(2L)
                          .manifestPath("staged")));
      assertEquals("txn-1", created.getTransactionId());
      assertEquals("final", created.getVersions().get(0).getManifestPath());
      JsonNode entry = requests.get("/v1/table/version/batch-create").get("entries").get(0);
      assertEquals("test_table", entry.get("id").get(1).asText());
      assertEquals(2, entry.get("version").asLong());
      assertEquals("staged", entry.get("manifest_path").asText());

      BatchCommitTablesResponse committed =
          client.batchCommitTables(
              new BatchCommitTablesRequest()
                  .addOperationsItem(
                      new CommitTableOperation()
                          .declareTable(new DeclareTableRequest().id(tableId))));
      assertEquals("txn-2", committed.getTransactionId());
      assertEquals("loc", committed.getResults().get(0).getDeclareTable().getLocation());
      JsonNode operation = requests.get("/v1/table/batch-commit").get("operations").get(0);
      assertEquals("test_table", operation.get("declare_table").get("id").get(1).asText());
    } finally {
      server.stop(0);
    }

    // An adapter whose backend lacks the operation reports the typed unsupported error.
    org.lance.namespace.errors.UnsupportedOperationException unsupported =
        assertThrows(
            org.lance.namespace.errors.UnsupportedOperationException.class,
            () ->
                namespace.batchCommitTables(
                    new BatchCommitTablesRequest().operations(new ArrayList<>())));
    // The message comes from the server, so the request left the client.
    assertTrue(
        unsupported.getMessage().contains("batch_commit_tables not implemented"),
        unsupported.getMessage());
  }

  @Test
  void testCloseWaitsForInFlightDescribeTable() throws Exception {
    byte[] responseBody =
        "{\"location\":\"memory://workspace/test_table\",\"version\":1}"
            .getBytes(StandardCharsets.UTF_8);
    CountDownLatch requestInFlight = new CountDownLatch(1);
    CountDownLatch releaseResponse = new CountDownLatch(1);
    HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
    server.createContext(
        "/v1/table/",
        exchange -> {
          try {
            exchange.getRequestBody().transferTo(OutputStream.nullOutputStream());
            requestInFlight.countDown();
            if (!releaseResponse.await(15, TimeUnit.SECONDS)) {
              exchange.sendResponseHeaders(504, -1);
              return;
            }
            exchange.getResponseHeaders().set("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, responseBody.length);
            exchange.getResponseBody().write(responseBody);
          } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
          } finally {
            exchange.close();
          }
        });

    ExecutorService executor = Executors.newSingleThreadExecutor();
    try (RestNamespace client = new RestNamespace()) {
      server.start();
      client.initialize(
          Map.of("uri", "http://127.0.0.1:" + server.getAddress().getPort()), allocator);
      DescribeTableRequest request =
          new DescribeTableRequest().id(Arrays.asList("workspace", "test_table"));
      Future<DescribeTableResponse> describe = executor.submit(() -> client.describeTable(request));
      FutureTask<Void> close = new FutureTask<>(client::close, null);
      Thread closer = new Thread(close);
      closer.setDaemon(true);
      try {
        assertTrue(
            requestInFlight.await(10, TimeUnit.SECONDS), "Server did not receive describeTable");
        closer.start();
        // Observe the closer waiting for the in-flight call before releasing the response.
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
        while (!close.isDone() && closer.getState() != Thread.State.WAITING) {
          assertTrue(System.nanoTime() < deadline, "close did not wait for describeTable");
          Thread.yield();
        }
        assertFalse(close.isDone(), "close completed while the response was pending");
      } finally {
        releaseResponse.countDown();
      }

      DescribeTableResponse response = describe.get(10, TimeUnit.SECONDS);
      close.get(10, TimeUnit.SECONDS);
      assertEquals("memory://workspace/test_table", response.getLocation());
      assertEquals(Long.valueOf(1), response.getVersion());
      assertThrows(IllegalStateException.class, () -> client.describeTable(request));
    } finally {
      server.stop(0);
      executor.shutdownNow();
      assertTrue(executor.awaitTermination(5, TimeUnit.SECONDS));
    }
  }

  @Test
  void testConcurrentCloseAndUse() throws Exception {
    // Racing close() against in-flight native calls used to free the native namespace underneath
    // them and abort the JVM. Callers must either finish or see a closed namespace.
    Map<String, String> clientConfig = new HashMap<>();
    clientConfig.put("uri", "http://127.0.0.1:" + port);
    ExecutorService pool = Executors.newFixedThreadPool(3);
    try {
      for (int round = 0; round < 20; round++) {
        RestNamespace client = new RestNamespace();
        client.initialize(clientConfig, allocator);
        CountDownLatch start = new CountDownLatch(1);
        List<Future<?>> futures = new ArrayList<>();
        futures.add(
            pool.submit(
                () -> {
                  start.await();
                  try {
                    for (int i = 0; i < 20; i++) {
                      assertNotNull(client.listNamespaces(new ListNamespacesRequest()));
                    }
                  } catch (IllegalStateException e) {
                    assertTrue(e.getMessage().contains("RestNamespace not initialized"));
                  }
                  return null;
                }));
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
      }
    } finally {
      pool.shutdownNow();
    }
  }

  @Test
  void testCloseBeforeNativeHandoff() throws Exception {
    namespace.createNamespace(new CreateNamespaceRequest().id(Arrays.asList("workspace")));
    namespace.createTable(
        new CreateTableRequest().id(Arrays.asList("workspace", "test_table")),
        createTestTableData());

    // Dataset.open describes the table and then hands the namespace to native code. Closing in
    // between used to leave native code with a dangling handle and abort the JVM.
    RestNamespace client =
        new RestNamespace() {
          @Override
          public DescribeTableResponse describeTable(DescribeTableRequest request) {
            DescribeTableResponse response = super.describeTable(request);
            close();
            return response;
          }
        };
    Map<String, String> clientConfig = new HashMap<>();
    clientConfig.put("uri", "http://127.0.0.1:" + port);
    client.initialize(clientConfig, allocator);

    IllegalStateException e =
        assertThrows(
            IllegalStateException.class,
            () ->
                Dataset.open()
                    .allocator(allocator)
                    .namespaceClient(client)
                    .tableId(Arrays.asList("workspace", "test_table"))
                    .build());
    assertTrue(e.getMessage().contains("RestNamespace not initialized"));

    // Fragment writes release their Arrow inputs on the error path, which must not swallow the
    // error for a closed namespace.
    try (ArrowStreamReader reader =
        new ArrowStreamReader(new ByteArrayInputStream(createTestTableData()), allocator)) {
      reader.loadNextBatch();
      assertThrows(
          IllegalStateException.class,
          () ->
              Fragment.write()
                  .datasetUri(tempDir.resolve("unused").toString())
                  .allocator(allocator)
                  .data(reader.getVectorSchemaRoot())
                  .namespaceClient(client)
                  .tableId(Arrays.asList("workspace", "test_table"))
                  .execute());
    }

    // An open namespace still hands over a working client.
    try (Dataset dataset =
        Dataset.open()
            .allocator(allocator)
            .namespaceClient(namespace)
            .tableId(Arrays.asList("workspace", "test_table"))
            .build()) {
      assertEquals(3, dataset.countRows());
    }
  }

  @Test
  void testLifecycleCallsFromContextProviderFailFast() {
    // A context provider runs inside a namespace operation, which holds the read lock. Lifecycle
    // calls from it must be rejected instead of waiting forever for the write lock.
    Map<String, String> clientConfig = new HashMap<>();
    clientConfig.put("uri", "http://127.0.0.1:" + port);
    RestNamespace client = new RestNamespace();
    List<String> rejections = new CopyOnWriteArrayList<>();
    client.initialize(
        clientConfig,
        allocator,
        (operation, objectId) -> {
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
          return new HashMap<>();
        });

    assertNotNull(client.listNamespaces(new ListNamespacesRequest()));
    assertEquals(2, rejections.size());
    assertTrue(rejections.get(0).contains("cannot be closed from a callback"));
    assertTrue(rejections.get(1).contains("cannot be initialized from a callback"));

    // Outside the callback the namespace closes normally.
    client.close();
    assertThrows(IllegalStateException.class, client::namespaceId);
  }

  @Test
  void testDescribeAndDropTableIndexForwardIndexNameWithoutMutation() throws Exception {
    List<String> tableId = Arrays.asList("index_param_table");
    namespace.createTable(new CreateTableRequest().id(tableId), createTestTableData());
    namespace.createTableIndex(
        new CreateTableIndexRequest().id(tableId).column("id").indexType("BTREE").name("idx_a"));
    namespace.createTableIndex(
        new CreateTableIndexRequest().id(tableId).column("age").indexType("BITMAP").name("idx_b"));

    // Explicit indexName populates missing request.indexName without mutating the request.
    DescribeTableIndexStatsRequest nullNameStatsReq =
        new DescribeTableIndexStatsRequest().id(tableId);
    DescribeTableIndexStatsResponse statsA =
        namespace.describeTableIndexStats(nullNameStatsReq, "idx_a");
    assertNotNull(statsA);
    assertEquals(Long.valueOf(3L), statsA.getNumIndexedRows());
    assertNull(nullNameStatsReq.getIndexName());

    DescribeTableIndexStatsResponse statsB =
        namespace.describeTableIndexStats(nullNameStatsReq, "idx_b");
    assertNotNull(statsB);
    assertEquals(Long.valueOf(3L), statsB.getNumIndexedRows());
    assertNotEquals(statsA.getIndexType(), statsB.getIndexType());
    assertNull(nullNameStatsReq.getIndexName());

    // Explicit indexName overrides a differing request.indexName without mutating the request.
    DescribeTableIndexStatsRequest statsReqWithIdxA =
        new DescribeTableIndexStatsRequest().id(tableId).indexName("idx_a");
    DescribeTableIndexStatsResponse overriddenStats =
        namespace.describeTableIndexStats(statsReqWithIdxA, "idx_b");
    assertEquals(statsB.getIndexType(), overriddenStats.getIndexType());
    assertEquals("idx_a", statsReqWithIdxA.getIndexName());

    // Matching indexName succeeds and leaves request unchanged.
    DescribeTableIndexStatsResponse matchingStats =
        namespace.describeTableIndexStats(statsReqWithIdxA, "idx_a");
    assertEquals(statsA.getIndexType(), matchingStats.getIndexType());
    assertEquals("idx_a", statsReqWithIdxA.getIndexName());

    // Null or empty indexName falls back to request.indexName.
    assertEquals(
        statsA.getIndexType(),
        namespace.describeTableIndexStats(statsReqWithIdxA, null).getIndexType());
    assertEquals(
        statsA.getIndexType(),
        namespace.describeTableIndexStats(statsReqWithIdxA, "").getIndexType());
    assertEquals("idx_a", statsReqWithIdxA.getIndexName());

    // Explicit indexName on dropTableIndex targets idx_b, leaving idx_a intact and request clean.
    DropTableIndexRequest dropReqWithIdxA =
        new DropTableIndexRequest().id(tableId).indexName("idx_a");
    DropTableIndexResponse dropBResp = namespace.dropTableIndex(dropReqWithIdxA, "idx_b");
    assertNotNull(dropBResp);
    assertEquals("idx_a", dropReqWithIdxA.getIndexName());

    ListTableIndicesResponse afterDropB =
        namespace.listTableIndices(new ListTableIndicesRequest().id(tableId));
    assertEquals(1, afterDropB.getIndexes().size());
    assertEquals("idx_a", afterDropB.getIndexes().get(0).getIndexName());

    // Explicit indexName on dropTableIndex with null request.indexName drops idx_a.
    DropTableIndexRequest nullNameDropReq = new DropTableIndexRequest().id(tableId);
    assertNotNull(namespace.dropTableIndex(nullNameDropReq, "idx_a"));
    assertNull(nullNameDropReq.getIndexName());

    ListTableIndicesResponse afterDropA =
        namespace.listTableIndices(new ListTableIndicesRequest().id(tableId));
    assertEquals(0, afterDropA.getIndexes().size());
  }

  @Test
  void testWriteDatasetBuilderEmptySchemaManagedVersioning(@TempDir Path managedDir)
      throws Exception {
    Map<String, String> backendConfig = new HashMap<>();
    backendConfig.put("root", managedDir.toString());
    backendConfig.put("table_version_tracking_enabled", "true");
    backendConfig.put("manifest_enabled", "true");
    backendConfig.put("ops_metrics_enabled", "true");

    List<String> tableId = Arrays.asList("empty_rest_managed");
    Schema schema = new Schema(Arrays.asList(Field.nullable("id", new ArrowType.Int(32, true))));

    try (RestAdapter managedAdapter = new RestAdapter("dir", backendConfig, "127.0.0.1", 0)) {
      managedAdapter.start();
      Map<String, String> clientConfig = new HashMap<>();
      clientConfig.put("uri", "http://127.0.0.1:" + managedAdapter.getPort());
      try (RestNamespace restNs = new RestNamespace()) {
        restNs.initialize(clientConfig, allocator);

        try (Dataset created =
            Dataset.write()
                .schema(schema)
                .namespaceClient(restNs)
                .tableId(tableId)
                .mode(WriteParams.WriteMode.CREATE)
                .execute()) {
          assertEquals(1, created.version());
          assertEquals(0, created.countRows());
          assertEquals(schema, created.getSchema());
        }

        ListTableVersionsResponse versions =
            restNs.listTableVersions(new ListTableVersionsRequest().id(tableId));
        assertTrue(
            versions.getVersions().stream().anyMatch(v -> Long.valueOf(1L).equals(v.getVersion())),
            "Expected version 1 in listTableVersions after REST schema-only CREATE");

        try (Dataset reopened = Dataset.open().namespaceClient(restNs).tableId(tableId).build()) {
          assertEquals(1, reopened.version());
          assertEquals(0, reopened.countRows());
          assertEquals(schema, reopened.getSchema());
        }
      }
    }
  }

  @Test
  void testDecimal128NarrowedThroughRestNamespace() throws Exception {
    List<String> tableId = Arrays.asList("rest_decimal32");
    String location = namespace.declareTable(new DeclareTableRequest().id(tableId)).getLocation();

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

    // Default mode (null => append) narrows both non-null and null rows.
    byte[] insertData =
        createDecimal128Ipc(
            new int[] {1, 2},
            new BigDecimal[] {new BigDecimal("42.50"), null},
            new BigDecimal[] {new BigDecimal("1.25"), null});
    InsertIntoTableResponse insertResp =
        namespace.insertIntoTable(new InsertIntoTableRequest().id(tableId), insertData);
    assertEquals(2L, insertResp.getNumInsertedRows());
    assertEquals(2L, insertResp.getVersion());

    // Explicit append inserts row 3, which remains untouched by mergeInsertIntoTable below.
    byte[] appendData =
        createDecimal128Ipc(
            new int[] {3},
            new BigDecimal[] {new BigDecimal("6.75")},
            new BigDecimal[] {new BigDecimal("-2.50")});
    InsertIntoTableResponse appendResp =
        namespace.insertIntoTable(
            new InsertIntoTableRequest().id(tableId).mode("append"), appendData);
    assertEquals(1L, appendResp.getNumInsertedRows());
    assertEquals(3L, appendResp.getVersion());

    byte[] mergeData =
        createDecimal128Ipc(
            new int[] {1},
            new BigDecimal[] {new BigDecimal("-7.25")},
            new BigDecimal[] {new BigDecimal("9.50")});
    MergeInsertIntoTableResponse mergeResp =
        namespace.mergeInsertIntoTable(
            new MergeInsertIntoTableRequest()
                .id(tableId)
                .addOnItem("id")
                .whenMatchedUpdateAll(true)
                .whenNotMatchedInsertAll(true),
            mergeData);
    assertEquals(1L, mergeResp.getNumUpdatedRows());
    assertEquals(4L, mergeResp.getVersion());

    // Verify persisted on-disk schema remained Decimal32(9, 2) for top-level and nested columns.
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

    byte[] queryData =
        namespace
            .queryTable(
                new QueryTableRequest().id(tableId).k(10).vector(new QueryTableRequestVector()))
            .getData();
    Map<Integer, List<BigDecimal>> rowsById = new HashMap<>();
    try (ArrowFileReader reader =
        new ArrowFileReader(new ByteArrayReadableSeekableByteChannel(queryData), allocator)) {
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
    assertEquals(Arrays.asList(new BigDecimal("-7.25"), new BigDecimal("9.50")), rowsById.get(1));
    assertEquals(Arrays.asList((BigDecimal) null, null), rowsById.get(2));
    assertEquals(Arrays.asList(new BigDecimal("6.75"), new BigDecimal("-2.50")), rowsById.get(3));

    byte[] overflowData =
        createDecimal128Ipc(
            new int[] {4},
            new BigDecimal[] {new BigDecimal("10000000.00")},
            new BigDecimal[] {new BigDecimal("1.00")});
    InvalidInputException overflow =
        assertThrows(
            InvalidInputException.class,
            () ->
                namespace.insertIntoTable(
                    new InsertIntoTableRequest().id(tableId).mode("append"), overflowData));
    assertTrue(overflow.getMessage().contains("Column 'd'"), overflow.getMessage());
    assertTrue(overflow.getMessage().contains("Decimal32(9, 2)"), overflow.getMessage());

    byte[] nestedOverflowData =
        createDecimal128Ipc(
            new int[] {1},
            new BigDecimal[] {new BigDecimal("1.00")},
            new BigDecimal[] {new BigDecimal("10000000.00")});
    InvalidInputException mergeOverflow =
        assertThrows(
            InvalidInputException.class,
            () ->
                namespace.mergeInsertIntoTable(
                    new MergeInsertIntoTableRequest()
                        .id(tableId)
                        .addOnItem("id")
                        .whenMatchedUpdateAll(true)
                        .whenNotMatchedInsertAll(true),
                    nestedOverflowData));
    assertTrue(
        mergeOverflow.getMessage().contains("Column 's.amount'"), mergeOverflow.getMessage());
    assertTrue(mergeOverflow.getMessage().contains("Decimal32(9, 2)"), mergeOverflow.getMessage());

    try (Dataset dataset = Dataset.open(location, allocator)) {
      assertEquals(4L, dataset.version());
    }

    // Overwrite mode replaces the schema with Decimal128 without narrowing.
    namespace.insertIntoTable(
        new InsertIntoTableRequest().id(tableId).mode("overwrite"), overflowData);
    try (Dataset dataset = Dataset.open(location, allocator)) {
      assertEquals(
          new ArrowType.Decimal(18, 2, 128),
          dataset.getLanceSchema().fields().stream()
              .filter(f -> f.getName().equals("d"))
              .findFirst()
              .orElseThrow()
              .getType());
    }

    // Declaring Decimal32 directly from Java is still rejected at the JNI boundary across
    // createTable, insertIntoTable, and mergeInsertIntoTable.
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
        writer.start();
        writer.writeBatch();
        writer.end();
      }
      decimal32Data = out.toByteArray();
    }
    UnsupportedOperationException insertReject =
        assertThrows(
            UnsupportedOperationException.class,
            () ->
                namespace.insertIntoTable(
                    new InsertIntoTableRequest().id(tableId).mode("append"), decimal32Data));
    assertTrue(insertReject.getMessage().contains("Column 'd'"), insertReject.getMessage());
    assertTrue(insertReject.getMessage().contains("Decimal128"), insertReject.getMessage());

    UnsupportedOperationException createReject =
        assertThrows(
            UnsupportedOperationException.class,
            () ->
                namespace.createTable(
                    new CreateTableRequest().id(Arrays.asList("rest_decimal32_new")),
                    decimal32Data));
    assertTrue(createReject.getMessage().contains("Column 'd'"), createReject.getMessage());
    assertTrue(createReject.getMessage().contains("Decimal128"), createReject.getMessage());

    UnsupportedOperationException mergeReject =
        assertThrows(
            UnsupportedOperationException.class,
            () ->
                namespace.mergeInsertIntoTable(
                    new MergeInsertIntoTableRequest()
                        .id(tableId)
                        .addOnItem("d")
                        .whenNotMatchedInsertAll(true),
                    decimal32Data));
    assertTrue(mergeReject.getMessage().contains("Column 'd'"), mergeReject.getMessage());
    assertTrue(mergeReject.getMessage().contains("Decimal128"), mergeReject.getMessage());
  }

  private byte[] createDecimal128Ipc(int[] ids, BigDecimal[] dVals, BigDecimal[] nestedVals)
      throws Exception {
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
}
