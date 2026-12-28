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
package org.lance;

import org.lance.namespace.CustomNamespace;
import org.lance.namespace.DirectoryNamespace;
import org.lance.namespace.model.CreateTableVersionRequest;
import org.lance.namespace.model.CreateTableVersionResponse;
import org.lance.operation.Append;
import org.lance.operation.OperationTestBase;
import org.lance.operation.UpdateConfig;
import org.lance.operation.UpdateMap;

import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.time.Duration;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class CommitBuilderTimeoutTest extends OperationTestBase {

  @Test
  void testZeroTimeoutRejected(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("zeroTimeout").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();
      assertThrows(
          IllegalArgumentException.class,
          () -> new CommitBuilder(dataset).commitTimeout(Duration.ZERO));
      assertThrows(
          IllegalArgumentException.class,
          () -> new CommitBuilder(dataset).commitTimeout(Duration.ofMillis(-1)));
    }
  }

  @Test
  void testNullDisablesTimeout(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("nullTimeout").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();
      FragmentMetadata fragment = testDataset.createNewFragment(10);
      try (Transaction txn =
          new Transaction.Builder()
              .readVersion(dataset.version())
              .operation(Append.builder().fragments(Collections.singletonList(fragment)).build())
              .build()) {
        try (Dataset committed = new CommitBuilder(dataset).commitTimeout(null).execute(txn)) {
          assertEquals(2, committed.version());
        }
      }
    }
  }

  @Test
  void testPositiveTimeoutSucceeds(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("posTimeout").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();
      FragmentMetadata fragment = testDataset.createNewFragment(10);
      try (Transaction txn =
          new Transaction.Builder()
              .readVersion(dataset.version())
              .operation(Append.builder().fragments(Collections.singletonList(fragment)).build())
              .build()) {
        try (Dataset committed =
            new CommitBuilder(dataset).commitTimeout(Duration.ofMinutes(5)).execute(txn)) {
          assertEquals(2, committed.version());
        }
      }
    }
  }

  @Test
  void testMaxRetriesZeroDisablesConflictRetriesAndRejectsNegative(@TempDir Path tempDir)
      throws Exception {
    List<String> tableId = Collections.singletonList("max_retries_zero");
    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));

    Map<String, String> dirProps = new HashMap<>();
    dirProps.put("root", tempDir.resolve("ns").toString());
    dirProps.put("table_version_tracking_enabled", "true");
    dirProps.put("manifest_enabled", "true");

    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        DirectoryNamespace inner = new DirectoryNamespace()) {
      inner.initialize(dirProps, allocator);

      AtomicBoolean injectConflict = new AtomicBoolean(false);
      AtomicInteger attempts = new AtomicInteger(0);
      CustomNamespace conflictOnFirstAttempt =
          new CustomNamespace(inner) {
            @Override
            public CreateTableVersionResponse createTableVersion(
                CreateTableVersionRequest request) {
              if (injectConflict.get() && attempts.incrementAndGet() == 1) {
                try (Dataset rival =
                    Dataset.open()
                        .allocator(allocator)
                        .namespaceClient(inner)
                        .tableId(tableId)
                        .build()) {
                  rival.updateConfig(
                      Collections.singletonMap("rival", String.valueOf(rival.version())));
                }
              }
              return super.createTableVersion(request);
            }
          };

      try (Dataset initial =
          Dataset.write()
              .allocator(allocator)
              .schema(schema)
              .namespaceClient(inner)
              .tableId(tableId)
              .mode(WriteParams.WriteMode.CREATE)
              .execute()) {
        assertEquals(1, initial.version());
      }

      try (Dataset created =
          Dataset.open()
              .allocator(allocator)
              .namespaceClient(conflictOnFirstAttempt)
              .tableId(tableId)
              .build()) {
        assertThrows(
            IllegalArgumentException.class, () -> new CommitBuilder(created).maxRetries(-1));
        assertThrows(
            IllegalArgumentException.class,
            () -> new CommitBuilder(created.uri(), allocator).maxRetries(-1));

        injectConflict.set(true);
        UpdateMap configMap =
            UpdateMap.builder().updates(Collections.singletonMap("writer", "candidate")).build();

        // 1. Dataset-based CommitBuilder with explicit maxRetries(0) must stop after 1 attempt.
        try (Transaction tx1 =
            new Transaction.Builder()
                .readVersion(created.version())
                .operation(UpdateConfig.builder().configUpdates(configMap).build())
                .build()) {
          RuntimeException ex =
              assertThrows(
                  RuntimeException.class,
                  () ->
                      new CommitBuilder(created)
                          .namespaceClient(conflictOnFirstAttempt)
                          .tableId(tableId)
                          .namespaceClientManagedVersioning(true)
                          .maxRetries(0)
                          .execute(tx1));
          assertEquals(1, attempts.get(), ex::toString);
        }

        // 2. URI-based CommitBuilder with explicit maxRetries(0) must also stop after 1 attempt.
        attempts.set(0);
        created.checkoutLatest();
        try (Transaction tx2 =
            new Transaction.Builder()
                .readVersion(created.version())
                .operation(UpdateConfig.builder().configUpdates(configMap).build())
                .build()) {
          RuntimeException ex =
              assertThrows(
                  RuntimeException.class,
                  () ->
                      new CommitBuilder(created.uri(), allocator)
                          .namespaceClient(conflictOnFirstAttempt)
                          .tableId(tableId)
                          .namespaceClientManagedVersioning(true)
                          .maxRetries(0)
                          .execute(tx2));
          assertEquals(1, attempts.get(), ex::toString);
        }

        // 3. Unset maxRetries keeps the native default retry budget and succeeds on attempt 2.
        attempts.set(0);
        created.checkoutLatest();
        try (Transaction tx3 =
                new Transaction.Builder()
                    .readVersion(created.version())
                    .operation(UpdateConfig.builder().configUpdates(configMap).build())
                    .build();
            Dataset committed =
                new CommitBuilder(created)
                    .namespaceClient(conflictOnFirstAttempt)
                    .tableId(tableId)
                    .namespaceClientManagedVersioning(true)
                    .execute(tx3)) {
          assertEquals(2, attempts.get());
          assertEquals("candidate", committed.getConfig().get("writer"));
        }
      }
    }
  }

  // Timeout *firing* behavior is covered by the Rust test
  // `test_commit_timeout_triggers`, which uses a throttled store for a reliable
  // trigger; reproducing it from Java without exposing throttling would be
  // flaky on fast runners.
}
