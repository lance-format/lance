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
import org.lance.FragmentMetadata;
import org.lance.LockManager;
import org.lance.namespace.model.CreateNamespaceRequest;
import org.lance.namespace.model.CreateNamespaceResponse;
import org.lance.namespace.model.CreateTableRequest;
import org.lance.namespace.model.CreateTableResponse;
import org.lance.namespace.model.DescribeNamespaceRequest;
import org.lance.namespace.model.DescribeNamespaceResponse;
import org.lance.namespace.model.DescribeTableRequest;
import org.lance.namespace.model.DescribeTableResponse;
import org.lance.namespace.model.DropNamespaceRequest;
import org.lance.namespace.model.DropNamespaceResponse;
import org.lance.namespace.model.DropTableRequest;
import org.lance.namespace.model.DropTableResponse;
import org.lance.namespace.model.ListNamespacesRequest;
import org.lance.namespace.model.ListNamespacesResponse;
import org.lance.namespace.model.ListTablesRequest;
import org.lance.namespace.model.ListTablesResponse;
import org.lance.namespace.model.NamespaceExistsRequest;
import org.lance.namespace.model.RenameTableRequest;
import org.lance.namespace.model.RenameTableResponse;
import org.lance.namespace.model.TableExistsRequest;

import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayOutputStream;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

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
  void testConcurrentCloseWaitsForInFlightRequest() throws Exception {
    namespace.close();
    namespace = new RestNamespace();
    CountDownLatch entered = new CountDownLatch(1);
    CountDownLatch finishRequest = new CountDownLatch(1);
    namespace.initialize(
        Map.of("uri", "http://127.0.0.1:" + port),
        allocator,
        (operation, objectId) -> {
          entered.countDown();
          try {
            if (!finishRequest.await(5, TimeUnit.SECONDS)) {
              throw new IllegalStateException("Timed out waiting to finish namespace request");
            }
          } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
          }
          return Map.of();
        });
    ExecutorService executor = Executors.newFixedThreadPool(3);
    try {
      Future<ListNamespacesResponse> request =
          executor.submit(() -> namespace.listNamespaces(new ListNamespacesRequest()));
      assertTrue(entered.await(5, TimeUnit.SECONDS));
      CountDownLatch closing = new CountDownLatch(2);
      Runnable close =
          () -> {
            closing.countDown();
            namespace.close();
          };
      Future<?> firstClose = executor.submit(close);
      Future<?> secondClose = executor.submit(close);
      assertTrue(closing.await(5, TimeUnit.SECONDS));
      assertThrows(TimeoutException.class, () -> firstClose.get(50, TimeUnit.MILLISECONDS));
      assertThrows(TimeoutException.class, () -> secondClose.get(50, TimeUnit.MILLISECONDS));
      finishRequest.countDown();
      assertNotNull(request.get(5, TimeUnit.SECONDS));
      firstClose.get(5, TimeUnit.SECONDS);
      secondClose.get(5, TimeUnit.SECONDS);
      assertThrows(IllegalStateException.class, namespace::namespaceId);
      assertThrows(
          IllegalStateException.class, () -> namespace.describeTable(new DescribeTableRequest()));
      assertThrows(IllegalStateException.class, namespace::retrieveOpsMetrics);
      assertThrows(IllegalStateException.class, namespace::resetOpsMetrics);
      assertThrows(IllegalStateException.class, namespace::getNativeHandle);
    } finally {
      finishRequest.countDown();
      executor.shutdownNow();
      assertTrue(executor.awaitTermination(5, TimeUnit.SECONDS));
    }
  }

  @Test
  void testConcurrentInitialize() throws Exception {
    namespace.close();
    namespace = new RestNamespace();
    ExecutorService executor = Executors.newFixedThreadPool(2);
    try {
      CountDownLatch start = new CountDownLatch(1);
      Callable<Boolean> initialize =
          () -> {
            start.await();
            try {
              namespace.initialize(Map.of("uri", "http://127.0.0.1:" + port), allocator);
              return true;
            } catch (IllegalStateException e) {
              assertEquals("RestNamespace already initialized", e.getMessage());
              return false;
            }
          };
      Future<Boolean> first = executor.submit(initialize);
      Future<Boolean> second = executor.submit(initialize);
      start.countDown();
      assertNotEquals(first.get(5, TimeUnit.SECONDS), second.get(5, TimeUnit.SECONDS));
      assertNotNull(namespace.namespaceId());
    } finally {
      executor.shutdownNow();
      assertTrue(executor.awaitTermination(5, TimeUnit.SECONDS));
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"close", "initialize"})
  void testLifecycleReentryFromContextProvider(String lifecycleMethod) throws Exception {
    RestNamespace client = new RestNamespace();
    Map<String, String> config = Map.of("uri", "http://127.0.0.1:" + port);
    AtomicInteger rejectedChanges = new AtomicInteger();
    client.initialize(
        config,
        allocator,
        (operation, objectId) -> {
          IllegalStateException error =
              assertThrows(
                  IllegalStateException.class,
                  () -> {
                    if (lifecycleMethod.equals("close")) {
                      client.close();
                    } else {
                      client.initialize(config, allocator);
                    }
                  });
          assertTrue(error.getMessage().contains("context provider"));
          rejectedChanges.incrementAndGet();
          return Map.of();
        });
    ExecutorService executor =
        Executors.newSingleThreadExecutor(
            runnable -> {
              // A regressed read-to-write lock upgrade cannot be interrupted.
              Thread thread = new Thread(runnable);
              thread.setDaemon(true);
              return thread;
            });
    Future<?> request =
        executor.submit(
            () -> {
              assertNotNull(client.listNamespaces(new ListNamespacesRequest()));
              // The callback guard must be cleared on the same thread before closing.
              client.close();
            });
    try {
      request.get(5, TimeUnit.SECONDS);
      assertEquals(1, rejectedChanges.get());
    } finally {
      executor.shutdownNow();
      if (request.isDone()) {
        client.close();
      }
    }
  }

  @Test
  void testNativeHandleHandoffPinsNamespace() throws Exception {
    CountDownLatch entered = new CountDownLatch(1);
    CountDownLatch finishHandoff = new CountDownLatch(1);
    AtomicBoolean firstRead = new AtomicBoolean(true);
    RestNamespace client =
        new RestNamespace() {
          @Override
          public LockManager.ReadLock acquireReadLock() {
            LockManager.ReadLock readLock = super.acquireReadLock();
            if (firstRead.compareAndSet(true, false)) {
              entered.countDown();
              try {
                if (!finishHandoff.await(5, TimeUnit.SECONDS)) {
                  throw new IllegalStateException("Timed out waiting to finish native handoff");
                }
              } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                readLock.close();
                throw new IllegalStateException(e);
              } catch (RuntimeException e) {
                readLock.close();
                throw e;
              }
            }
            return readLock;
          }
        };
    client.initialize(Map.of("uri", "http://127.0.0.1:" + port), allocator);
    ExecutorService executor = Executors.newFixedThreadPool(2);
    try (IntVector values = new IntVector("id", allocator);
        VectorSchemaRoot root = VectorSchemaRoot.of(values)) {
      values.allocateNew(1);
      values.set(0, 1);
      root.setRowCount(1);
      Future<List<FragmentMetadata>> write =
          executor.submit(
              () ->
                  Fragment.write()
                      .datasetUri(tempDir.resolve("namespace_handoff").toString())
                      .allocator(allocator)
                      .data(root)
                      .namespaceClient(client)
                      .tableId(Arrays.asList("table"))
                      .execute());
      assertTrue(entered.await(5, TimeUnit.SECONDS));
      CountDownLatch closing = new CountDownLatch(1);
      Future<?> close =
          executor.submit(
              () -> {
                closing.countDown();
                client.close();
              });
      assertTrue(closing.await(5, TimeUnit.SECONDS));
      assertThrows(TimeoutException.class, () -> close.get(50, TimeUnit.MILLISECONDS));
      finishHandoff.countDown();
      assertEquals(1, write.get(5, TimeUnit.SECONDS).size());
      close.get(5, TimeUnit.SECONDS);
    } finally {
      finishHandoff.countDown();
      executor.shutdownNow();
      assertTrue(executor.awaitTermination(5, TimeUnit.SECONDS));
      client.close();
    }
  }

  @Test
  void testClosedNamespacePassedToNativeWriter() {
    namespace.close();
    try (IntVector values = new IntVector("id", allocator);
        VectorSchemaRoot root = VectorSchemaRoot.of(values)) {
      values.allocateNew(1);
      values.set(0, 1);
      root.setRowCount(1);
      IllegalArgumentException error =
          assertThrows(
              IllegalArgumentException.class,
              () ->
                  Fragment.write()
                      .datasetUri(tempDir.resolve("closed_namespace").toString())
                      .allocator(allocator)
                      .data(root)
                      .namespaceClient(namespace)
                      .tableId(Arrays.asList("table"))
                      .execute());
      assertTrue(error.getMessage().contains("closed"));
    }
  }

  @Test
  void testNamespaceId() {
    String namespaceId = namespace.namespaceId();
    assertNotNull(namespaceId);
    assertTrue(namespaceId.contains("RestNamespace"));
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

    try (Dataset dataset =
        Dataset.open()
            .allocator(allocator)
            .namespaceClient(namespace)
            .tableId(createReq.getId())
            .build()) {
      namespace.close();
      assertEquals(3, dataset.countRows());
    }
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
}
