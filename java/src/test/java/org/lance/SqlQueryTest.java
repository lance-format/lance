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

import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexType;
import org.lance.index.scalar.ScalarIndexParams;
import org.lance.merge.MergeInsertParams;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Optional;

public class SqlQueryTest {
  private static final String NAME = "sqlquery_test_dataset";
  private static BufferAllocator allocator;
  private static Dataset dataset;

  @BeforeAll
  static void setup(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve(NAME).toString();
    allocator = new RootAllocator();
    TestUtils.SimpleTestDataset testDataset =
        new TestUtils.SimpleTestDataset(allocator, datasetPath);
    testDataset.createEmptyDataset().close();
    // write id with value from 0 to 39
    dataset = testDataset.write(1, 40);
  }

  @AfterAll
  static void tearDown() {
    // Cleanup resources used by the tests
    if (dataset != null) {
      dataset.close();
    }
    if (allocator != null) {
      allocator.close();
    }
  }

  @Test
  public void testToRecordBatches() throws IOException {
    // Test normal query
    ArrowReader reader = dataset.sql("select * from " + NAME).tableName(NAME).intoBatchRecords();
    Assertions.assertEquals(
        "Schema<id: Int(32, true), name: Utf8>",
        reader.getVectorSchemaRoot().getSchema().toString());
    int rowCount = 0;
    int totalSum = 0;
    while (reader.loadNextBatch()) {
      rowCount += reader.getVectorSchemaRoot().getRowCount();
      for (int index = 0; index < reader.getVectorSchemaRoot().getRowCount(); index++) {
        int id = (Integer) reader.getVectorSchemaRoot().getVector(0).getObject(index);
        totalSum += id;
      }
    }
    Assertions.assertEquals(40, rowCount);
    Assertions.assertEquals(780, totalSum);
    reader.close();

    // Test agg query
    reader = dataset.sql("select sum(id) from " + NAME).tableName(NAME).intoBatchRecords();
    Assertions.assertEquals(
        "Schema<sum(sqlquery_test_dataset.id): Int(64, true)>",
        reader.getVectorSchemaRoot().getSchema().toString());
    Assertions.assertTrue(reader.loadNextBatch());
    long sum = (Long) reader.getVectorSchemaRoot().getVector(0).getObject(0);
    Assertions.assertEquals(780, sum);
    reader.close();

    // Test empty result
    reader =
        dataset.sql("select * from " + NAME + " where id < 0").tableName(NAME).intoBatchRecords();
    Assertions.assertEquals(
        "Schema<id: Int(32, true), name: Utf8>",
        reader.getVectorSchemaRoot().getSchema().toString());
    rowCount = 0;
    while (reader.loadNextBatch()) {
      rowCount += reader.getVectorSchemaRoot().getRowCount();
    }
    Assertions.assertEquals(0, rowCount);
    reader.close();

    // Test withRowId and rowAddr
    reader =
        dataset
            .sql("select id, name, _rowid, _rowaddr from " + NAME)
            .tableName(NAME)
            .withRowId(true)
            .withRowAddr(true)
            .intoBatchRecords();
    Assertions.assertEquals(
        "Schema<id: Int(32, true), name: Utf8, _rowid: Int(64, false), _rowaddr: Int(64, false)>",
        reader.getVectorSchemaRoot().getSchema().toString());
    reader.close();
  }

  @Test
  public void testRegisterArrow() throws Exception {
    // An in-memory Arrow relation (column `id`) to semi-join against the dataset; 100 is absent.
    Schema idSchema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));
    try (VectorSchemaRoot ids = VectorSchemaRoot.create(idSchema, allocator)) {
      ids.allocateNew();
      IntVector idVector = (IntVector) ids.getVector("id");
      int[] wanted = {1, 5, 39, 100};
      for (int i = 0; i < wanted.length; i++) {
        idVector.setSafe(i, wanted[i]);
      }
      ids.setRowCount(wanted.length);

      // The native side consumes the stream; we allocate and close it (try-with-resources).
      try (ArrowArrayStream stream = toStream(ids)) {
        ArrowReader reader =
            dataset
                .sql(
                    "select id from "
                        + NAME
                        + " where id in (select id from filter_ids) order by id")
                .tableName(NAME)
                .registerArrow("filter_ids", stream)
                .intoBatchRecords();
        List<Integer> got = new ArrayList<>();
        while (reader.loadNextBatch()) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          for (int i = 0; i < root.getRowCount(); i++) {
            got.add((Integer) root.getVector(0).getObject(i));
          }
        }
        reader.close();
        // 100 is not in the dataset; the rest are the intersection, in order.
        Assertions.assertEquals(Arrays.asList(1, 5, 39), got);
      }
    }
  }

  @Test
  public void testRegisterArrowMultiple() throws Exception {
    // Register two relations in one query and join both; only ids present in all three survive.
    try (VectorSchemaRoot a = idTable(1, 2, 3, 10);
        VectorSchemaRoot b = idTable(2, 3, 4, 10);
        ArrowArrayStream sa = toStream(a);
        ArrowArrayStream sb = toStream(b)) {
      ArrowReader reader =
          dataset
              .sql(
                  "select id from "
                      + NAME
                      + " where id in (select id from a) and id in (select id from b) order by id")
              .tableName(NAME)
              .registerArrow("a", sa)
              .registerArrow("b", sb)
              .intoBatchRecords();
      List<Integer> got = new ArrayList<>();
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        for (int i = 0; i < root.getRowCount(); i++) {
          got.add((Integer) root.getVector(0).getObject(i));
        }
      }
      reader.close();
      // a = {1,2,3,10}, b = {2,3,4,10}, dataset ids 0..39, so the intersection is {2,3,10}.
      Assertions.assertEquals(Arrays.asList(2, 3, 10), got);
    }
  }

  @Test
  public void testRegisterArrowValidationAndReuse() throws Exception {
    // registerArrow rejects invalid inputs at the boundary.
    try (VectorSchemaRoot ids = idTable(1, 2);
        ArrowArrayStream stream = toStream(ids)) {
      SqlQuery q = dataset.sql("select id from " + NAME).tableName(NAME);
      Assertions.assertThrows(IllegalArgumentException.class, () -> q.registerArrow("", stream));
      Assertions.assertThrows(IllegalArgumentException.class, () -> q.registerArrow(null, stream));
      Assertions.assertThrows(IllegalArgumentException.class, () -> q.registerArrow("ids", null));
    }

    // A query with registered relations is single-use: the stream is consumed on the first call,
    // so a second intoBatchRecords() throws rather than handing JNI a dead stream.
    try (VectorSchemaRoot ids = idTable(1, 2);
        ArrowArrayStream stream = toStream(ids)) {
      SqlQuery q =
          dataset
              .sql("select id from " + NAME + " where id in (select id from ids)")
              .tableName(NAME)
              .registerArrow("ids", stream);
      q.intoBatchRecords().close();
      Assertions.assertThrows(IllegalStateException.class, q::intoBatchRecords);

      // Registering another relation after the query is consumed is also rejected.
      try (VectorSchemaRoot more = idTable(3);
          ArrowArrayStream moreStream = toStream(more)) {
        Assertions.assertThrows(
            IllegalStateException.class, () -> q.registerArrow("more", moreStream));
      }
    }

    // A relation whose name resolves to the query's own table name would hide the dataset, so the
    // native build rejects it (the Rust InvalidInput surfaces as IllegalArgumentException). Assert
    // on the message too: DataFusion's own "table already exists" error maps to the same exception.
    try (VectorSchemaRoot ids = idTable(1, 2);
        ArrowArrayStream stream = toStream(ids)) {
      SqlQuery q =
          dataset.sql("select id from " + NAME).tableName(NAME).registerArrow(NAME, stream);
      IllegalArgumentException error =
          Assertions.assertThrows(IllegalArgumentException.class, q::intoBatchRecords);
      Assertions.assertTrue(
          error.getMessage().contains("resolves to")
              && error.getMessage().contains("the query's table name '" + NAME + "'"),
          "unexpected message: " + error.getMessage());
    }
  }

  @Test
  public void testEarlyErrorsReleaseExportedArrowStreams() throws Exception {
    try (BufferAllocator childAlloc =
        allocator.newChildAllocator("stream-leak-check", 0, Long.MAX_VALUE)) {
      // 1. SqlQuery with multiple streams where the first fails registration must still release
      // subsequent streams (zeroing ArrowArrayStream.release and closing the underlying reader).
      try (ArrowArrayStream s1 = toOwnedRootStream(childAlloc, 1, 2);
          ArrowArrayStream s2 = toOwnedRootStream(childAlloc, 3, 4)) {
        SqlQuery q =
            dataset
                .sql("select id from " + NAME)
                .tableName(NAME)
                .registerArrow(NAME, s1)
                .registerArrow("valid_other", s2);
        Assertions.assertThrows(IllegalArgumentException.class, q::intoBatchRecords);
        Assertions.assertEquals(0L, s1.snapshot().release);
        Assertions.assertEquals(0L, s2.snapshot().release);
      }
      Assertions.assertEquals(0, childAlloc.getAllocatedMemory());

      // 2. Dataset.createIndex failing early on invalid indexUUID must release preprocessedData.
      try (ArrowArrayStream stream = toOwnedRootStream(childAlloc, 1, 2)) {
        IndexParams params =
            IndexParams.builder()
                .setScalarIndexParams(ScalarIndexParams.create("btree", "{}"))
                .build();
        IndexOptions opts =
            IndexOptions.builder(Collections.singletonList("id"), IndexType.BTREE, params)
                .withIndexUUID("not-a-valid-uuid")
                .withPreprocessedData(stream)
                .build();
        Assertions.assertThrows(IllegalArgumentException.class, () -> dataset.createIndex(opts));
        Assertions.assertEquals(0L, stream.snapshot().release);
      }
      Assertions.assertEquals(0, childAlloc.getAllocatedMemory());

      // 3. Dataset.mergeInsert failing job creation (unknown key column) must release stream.
      try (ArrowArrayStream stream = toOwnedRootStream(childAlloc, 1, 2)) {
        Assertions.assertThrows(
            IllegalArgumentException.class,
            () ->
                dataset.mergeInsert(
                    new MergeInsertParams(Collections.singletonList("missing_key_col")), stream));
        Assertions.assertEquals(0L, stream.snapshot().release);
      }
      Assertions.assertEquals(0, childAlloc.getAllocatedMemory());

      // 4. Stale Fragment column operations failing fragment lookup must release stream.
      Fragment staleFragment =
          new Fragment(
              dataset, new FragmentMetadata(9999, Collections.emptyList(), 0L, null, null));
      try (ArrowArrayStream sAdd = toOwnedRootStream(childAlloc, 1, 2);
          ArrowArrayStream sMerge = toOwnedRootStream(childAlloc, 1, 2);
          ArrowArrayStream sUpdate = toOwnedRootStream(childAlloc, 1, 2)) {
        Assertions.assertThrows(
            IllegalArgumentException.class, () -> staleFragment.addColumns(sAdd, Optional.empty()));
        Assertions.assertEquals(0L, sAdd.snapshot().release);

        Assertions.assertThrows(
            IllegalArgumentException.class, () -> staleFragment.mergeColumns(sMerge, "id", "id"));
        Assertions.assertEquals(0L, sMerge.snapshot().release);

        Assertions.assertThrows(
            IllegalArgumentException.class, () -> staleFragment.updateColumns(sUpdate, "id", "id"));
        Assertions.assertEquals(0L, sUpdate.snapshot().release);
      }
      Assertions.assertEquals(0, childAlloc.getAllocatedMemory());
    }
  }

  /**
   * Export an {@link ArrowReader} that owns an already-allocated {@link VectorSchemaRoot}, so
   * failing to invoke the C Data stream release callback leaks both the JNI callback handle and
   * off-heap Arrow buffers on {@code targetAlloc}.
   */
  private ArrowArrayStream toOwnedRootStream(BufferAllocator targetAlloc, int... ids) {
    VectorSchemaRoot ownedRoot = idTable(targetAlloc, ids);
    ArrowReader reader =
        new ArrowReader(targetAlloc) {
          private boolean first = true;

          @Override
          public boolean loadNextBatch() {
            if (first) {
              first = false;
              return true;
            }
            return false;
          }

          @Override
          public long bytesRead() {
            return 0;
          }

          @Override
          protected void closeReadSource() {
            ownedRoot.close();
          }

          @Override
          protected Schema readSchema() {
            return ownedRoot.getSchema();
          }

          @Override
          public VectorSchemaRoot getVectorSchemaRoot() {
            return ownedRoot;
          }
        };
    ArrowArrayStream stream = ArrowArrayStream.allocateNew(targetAlloc);
    Data.exportArrayStream(targetAlloc, reader, stream);
    return stream;
  }

  /** Build a single-column (`id`: Int32) in-memory relation. */
  private VectorSchemaRoot idTable(int... ids) {
    return idTable(allocator, ids);
  }

  private VectorSchemaRoot idTable(BufferAllocator targetAlloc, int... ids) {
    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));
    VectorSchemaRoot root = VectorSchemaRoot.create(schema, targetAlloc);
    root.allocateNew();
    IntVector idVector = (IntVector) root.getVector("id");
    for (int i = 0; i < ids.length; i++) {
      idVector.setSafe(i, ids[i]);
    }
    root.setRowCount(ids.length);
    return root;
  }

  /**
   * Serialize a single-batch root to a self-contained Arrow C-Data stream (mirrors
   * MergeInsertTest).
   */
  private ArrowArrayStream toStream(VectorSchemaRoot root) throws IOException {
    return toStream(root, allocator);
  }

  private ArrowArrayStream toStream(VectorSchemaRoot root, BufferAllocator targetAlloc)
      throws IOException {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
      writer.start();
      writer.writeBatch();
      writer.end();
    }
    ArrowStreamReader reader =
        new ArrowStreamReader(new ByteArrayInputStream(out.toByteArray()), targetAlloc);
    ArrowArrayStream stream = ArrowArrayStream.allocateNew(targetAlloc);
    Data.exportArrayStream(targetAlloc, reader, stream);
    return stream;
  }
}
