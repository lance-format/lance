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

import org.lance.delta.DatasetDelta;
import org.lance.delta.DatasetDeltaBuilder;
import org.lance.delta.DeltaScanOptions;
import org.lance.update.UpdateParams;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;
import org.apache.arrow.vector.util.ByteArrayReadableSeekableByteChannel;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.locks.LockSupport;
import java.util.stream.Collectors;

/** Tests for Dataset.delta() Java interface bridging Rust semantics. */
public class DeltaTest {

  @Test
  public void testInsertedRowsComparedAgainst(@TempDir Path tempDir) throws IOException {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      String uri = tempDir.resolve("delta_demo").toString();
      // Build initial batch (2 rows)
      Schema schema =
          new Schema(
              Arrays.asList(
                  Field.notNullable(
                      "id", new org.apache.arrow.vector.types.pojo.ArrowType.Int(32, true)),
                  Field.nullable(
                      "val", org.apache.arrow.vector.types.pojo.ArrowType.Utf8.INSTANCE)));

      VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
      root.allocateNew();
      IntVector idVec = (IntVector) root.getVector("id");
      VarCharVector valVec = (VarCharVector) root.getVector("val");
      idVec.setSafe(0, 1);
      idVec.setSafe(1, 2);
      valVec.setSafe(0, "a".getBytes());
      valVec.setSafe(1, "b".getBytes());
      root.setRowCount(2);
      byte[] batch1;
      // Create an output stream explicitly and pass it to ArrowStreamWriter
      ByteArrayOutputStream out = new ByteArrayOutputStream();
      try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
        writer.start();
        writer.writeBatch();
        writer.end();
      }
      batch1 = out.toByteArray();
      root.close();

      try (ArrowStreamReader reader1 =
              new ArrowStreamReader(new ByteArrayReadableSeekableByteChannel(batch1), allocator);
          org.apache.arrow.c.ArrowArrayStream stream1 =
              org.apache.arrow.c.ArrowArrayStream.allocateNew(allocator)) {
        Data.exportArrayStream(allocator, reader1, stream1);
        Dataset ds =
            Dataset.write().stream(stream1)
                .uri(uri)
                .mode(WriteParams.WriteMode.CREATE)
                .enableStableRowIds(true)
                .execute();

        // Append one row (v2)
        VectorSchemaRoot root2 = VectorSchemaRoot.create(schema, allocator);
        root2.allocateNew();
        IntVector idVec2 = (IntVector) root2.getVector("id");
        VarCharVector valVec2 = (VarCharVector) root2.getVector("val");
        idVec2.setSafe(0, 3);
        valVec2.setSafe(0, "c".getBytes());
        root2.setRowCount(1);
        byte[] batch2;
        ByteArrayOutputStream out2 = new ByteArrayOutputStream();
        try (ArrowStreamWriter writer2 = new ArrowStreamWriter(root2, null, out2)) {
          writer2.start();
          writer2.writeBatch();
          writer2.end();
        }
        batch2 = out2.toByteArray();
        root2.close();

        try (ArrowStreamReader reader2 =
                new ArrowStreamReader(new ByteArrayReadableSeekableByteChannel(batch2), allocator);
            ArrowArrayStream stream2 = ArrowArrayStream.allocateNew(allocator)) {
          Data.exportArrayStream(allocator, reader2, stream2);
          Dataset ds2 =
              Dataset.write().stream(stream2).uri(uri).mode(WriteParams.WriteMode.APPEND).execute();

          DatasetDelta delta = ds2.delta(1L);
          try (ArrowReader inserted = delta.getInsertedRows()) {
            int total = 0;
            boolean foundRow = false;

            while (inserted.loadNextBatch()) {
              VectorSchemaRoot outRoot = inserted.getVectorSchemaRoot();
              Schema outSchema = outRoot.getSchema();
              List<String> names =
                  outSchema.getFields().stream().map(Field::getName).collect(Collectors.toList());
              Assertions.assertTrue(names.contains("_row_created_at_version"));
              Assertions.assertTrue(names.contains("_row_last_updated_at_version"));

              IntVector outId = (IntVector) outRoot.getVector("id");
              VarCharVector outVal = (VarCharVector) outRoot.getVector("val");

              for (int i = 0; i < outRoot.getRowCount(); i++) {
                int id = outId.get(i);
                byte[] bytes = outVal.get(i);
                String val = new String(bytes, java.nio.charset.StandardCharsets.UTF_8);
                if (id == 3 && "c".equals(val)) {
                  foundRow = true;
                }
              }

              total += outRoot.getRowCount();
            }

            Assertions.assertEquals(1, total);
            Assertions.assertTrue(foundRow, "Inserted row (id=3, val=c) not found in delta");
          }

          List<String> system =
              List.of("_rowid", "_row_created_at_version", "_row_last_updated_at_version");
          DeltaScanOptions ids = DeltaScanOptions.builder().columns(List.of("id")).build();
          try (ArrowReader projected = delta.getInsertedRows(ids)) {
            Assertions.assertTrue(projected.loadNextBatch());
            VectorSchemaRoot batch = projected.getVectorSchemaRoot();
            List<String> names =
                batch.getSchema().getFields().stream()
                    .map(Field::getName)
                    .collect(Collectors.toList());
            Assertions.assertEquals("id", names.get(0));
            Assertions.assertEquals(system, names.subList(1, names.size()));
            Assertions.assertEquals(3, ((IntVector) batch.getVector("id")).get(0));
            Assertions.assertFalse(projected.loadNextBatch());
          }
          DeltaScanOptions metadataOnly = DeltaScanOptions.builder().columns(List.of()).build();
          try (ArrowReader metadata = delta.getInsertedRows(metadataOnly)) {
            Assertions.assertTrue(metadata.loadNextBatch());
            Assertions.assertEquals(
                system,
                metadata.getVectorSchemaRoot().getSchema().getFields().stream()
                    .map(Field::getName)
                    .collect(Collectors.toList()));
          }
          DeltaScanOptions unknown = DeltaScanOptions.builder().columns(List.of("missing")).build();
          IllegalArgumentException error =
              Assertions.assertThrows(
                  IllegalArgumentException.class, () -> delta.getInsertedRows(unknown));
          Assertions.assertTrue(error.getMessage().contains("missing"));
        }
      }
    }
  }

  @Test
  public void testListTransactionsExplicitRange(@TempDir Path tempDir) throws IOException {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      String uri = tempDir.resolve("delta_demo_tx").toString();
      Schema schema =
          new Schema(
              Arrays.asList(
                  Field.notNullable(
                      "id", new org.apache.arrow.vector.types.pojo.ArrowType.Int(32, true)),
                  Field.nullable(
                      "val", org.apache.arrow.vector.types.pojo.ArrowType.Utf8.INSTANCE)));

      // v1: create with two rows.
      byte[] batch1 = writeBatch(allocator, schema, new int[] {1, 2}, new String[] {"a", "b"});
      try (ArrowStreamReader reader1 =
              new ArrowStreamReader(new ByteArrayReadableSeekableByteChannel(batch1), allocator);
          ArrowArrayStream stream1 = ArrowArrayStream.allocateNew(allocator)) {
        Data.exportArrayStream(allocator, reader1, stream1);
        Dataset.write().stream(stream1)
            .uri(uri)
            .mode(WriteParams.WriteMode.CREATE)
            .execute()
            .close();
      }

      // v2: append one row.
      byte[] batch2 = writeBatch(allocator, schema, new int[] {3}, new String[] {"c"});
      try (ArrowStreamReader reader2 =
              new ArrowStreamReader(new ByteArrayReadableSeekableByteChannel(batch2), allocator);
          ArrowArrayStream stream2 = ArrowArrayStream.allocateNew(allocator)) {
        Data.exportArrayStream(allocator, reader2, stream2);
        try (Dataset ds2 =
            Dataset.write().stream(stream2).uri(uri).mode(WriteParams.WriteMode.APPEND).execute()) {
          DatasetDelta delta = ds2.delta(1L, 2L);
          List<Transaction> txs = delta.listTransactions();
          Assertions.assertEquals(1, txs.size(), "delta v1..v2 should contain exactly one txn");
        }
      }
    }
  }

  @Test
  public void testUpdatedRowsProjection(@TempDir Path tempDir) throws IOException {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      String uri = tempDir.resolve("delta_update_projection").toString();
      Schema schema =
          new Schema(
              List.of(
                  Field.notNullable("id", new ArrowType.Int(32, true)),
                  Field.nullable("*", ArrowType.Utf8.INSTANCE)));
      byte[] batch = writeBatch(allocator, schema, new int[] {1, 2}, new String[] {"a", "b"});
      try (ArrowStreamReader reader =
              new ArrowStreamReader(new ByteArrayReadableSeekableByteChannel(batch), allocator);
          ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
        Data.exportArrayStream(allocator, reader, stream);
        Dataset.write().stream(stream).uri(uri).enableStableRowIds(true).execute().close();
      }

      try (Dataset base = Dataset.open(uri, allocator);
          Dataset updated =
              base.update(new UpdateParams(Map.of("id", "11")).withWhere("id = 1")).getDataset();
          DatasetDelta delta = updated.delta(1L)) {
        List<String> systemColumns =
            List.of("_rowid", "_row_created_at_version", "_row_last_updated_at_version");
        DeltaScanOptions projection =
            DeltaScanOptions.builder().columns(List.of("*", "id")).build();
        try (ArrowReader reader = delta.getUpdatedRows(projection)) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          Assertions.assertEquals(
              List.of("*", "id", systemColumns.get(0), systemColumns.get(1), systemColumns.get(2)),
              root.getSchema().getFields().stream()
                  .map(Field::getName)
                  .collect(Collectors.toList()));
          Assertions.assertTrue(reader.loadNextBatch());
          Assertions.assertEquals(1, root.getRowCount());
          Assertions.assertEquals(11, ((IntVector) root.getVector("id")).get(0));
          Assertions.assertEquals("a", root.getVector("*").getObject(0).toString());
          Assertions.assertFalse(reader.loadNextBatch());
        }
        DeltaScanOptions star = DeltaScanOptions.builder().columns(List.of("*")).build();
        try (ArrowReader reader = delta.getUpdatedRows(star)) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          Assertions.assertEquals(
              List.of("*", systemColumns.get(0), systemColumns.get(1), systemColumns.get(2)),
              root.getSchema().getFields().stream()
                  .map(Field::getName)
                  .collect(Collectors.toList()));
          Assertions.assertTrue(reader.loadNextBatch());
          Assertions.assertEquals(1, root.getRowCount());
          Assertions.assertEquals("a", root.getVector("*").getObject(0).toString());
          Assertions.assertFalse(reader.loadNextBatch());
        }
        try (ArrowReader reader = delta.getUpdatedRows()) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          Assertions.assertEquals(schema.getFields(), root.getSchema().getFields().subList(0, 2));
          Assertions.assertEquals(5, root.getFieldVectors().size());
          Assertions.assertTrue(reader.loadNextBatch());
          Assertions.assertEquals(1, root.getRowCount());
          Assertions.assertEquals(11, ((IntVector) root.getVector("id")).get(0));
          Assertions.assertEquals("a", root.getVector("*").getObject(0).toString());
          Assertions.assertFalse(reader.loadNextBatch());
        }
        DeltaScanOptions empty = DeltaScanOptions.builder().columns(List.of()).build();
        try (ArrowReader reader = delta.getUpdatedRows(empty)) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          Assertions.assertEquals(
              systemColumns,
              root.getSchema().getFields().stream()
                  .map(Field::getName)
                  .collect(Collectors.toList()));
          Assertions.assertTrue(reader.loadNextBatch());
          Assertions.assertEquals(1, root.getRowCount());
          Assertions.assertFalse(reader.loadNextBatch());
        }
        DeltaScanOptions unknown = DeltaScanOptions.builder().columns(List.of("missing")).build();
        IllegalArgumentException error =
            Assertions.assertThrows(
                IllegalArgumentException.class, () -> delta.getUpdatedRows(unknown));
        Assertions.assertTrue(
            error.getMessage().contains("Column 'missing' not found in dataset version 2"));
        Assertions.assertThrows(NullPointerException.class, () -> delta.getUpdatedRows(null));

        delta.close();
        IllegalArgumentException closed =
            Assertions.assertThrows(
                IllegalArgumentException.class, () -> delta.getUpdatedRows(projection));
        Assertions.assertTrue(closed.getMessage().contains("DatasetDelta is closed"));
      }
    }
  }

  @Test
  public void testGetDeletedRowIds(@TempDir Path tempDir) throws IOException {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      String uri = tempDir.resolve("delta_demo_delete").toString();
      Schema schema =
          new Schema(
              Arrays.asList(
                  Field.notNullable(
                      "id", new org.apache.arrow.vector.types.pojo.ArrowType.Int(32, true)),
                  Field.nullable(
                      "val", org.apache.arrow.vector.types.pojo.ArrowType.Utf8.INSTANCE)));

      // v1: create with three rows, keeping stable row ids so deletions are reportable.
      byte[] batch1 =
          writeBatch(allocator, schema, new int[] {1, 2, 3}, new String[] {"a", "b", "c"});
      try (ArrowStreamReader reader1 =
              new ArrowStreamReader(new ByteArrayReadableSeekableByteChannel(batch1), allocator);
          ArrowArrayStream stream1 = ArrowArrayStream.allocateNew(allocator)) {
        Data.exportArrayStream(allocator, reader1, stream1);
        Dataset.write().stream(stream1)
            .uri(uri)
            .mode(WriteParams.WriteMode.CREATE)
            .enableStableRowIds(true)
            .execute()
            .close();
      }

      // v2: delete one row.
      try (Dataset ds = Dataset.open(uri, allocator)) {
        ds.delete("id = 2");
      }

      try (Dataset ds2 = Dataset.open(uri, allocator)) {
        DatasetDelta delta = ds2.delta(1L);
        try (ArrowReader deleted = delta.getDeletedRowIds()) {
          int total = 0;
          while (deleted.loadNextBatch()) {
            VectorSchemaRoot outRoot = deleted.getVectorSchemaRoot();
            List<String> names =
                outRoot.getSchema().getFields().stream()
                    .map(Field::getName)
                    .collect(Collectors.toList());
            Assertions.assertEquals(Arrays.asList("_rowid"), names);
            total += outRoot.getRowCount();
          }
          Assertions.assertEquals(1, total, "exactly one row was deleted");
        }
      }
    }
  }

  @Test
  public void testBuilderRejectsInvalidVersionSelection(@TempDir Path tempDir) throws IOException {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      String uri = tempDir.resolve("delta_conflicting_selection").toString();
      Schema schema =
          new Schema(
              Arrays.asList(
                  Field.notNullable(
                      "id", new org.apache.arrow.vector.types.pojo.ArrowType.Int(32, true)),
                  Field.nullable(
                      "val", org.apache.arrow.vector.types.pojo.ArrowType.Utf8.INSTANCE)));
      byte[] batch = writeBatch(allocator, schema, new int[] {1, 2}, new String[] {"a", "b"});
      try (ArrowStreamReader reader =
              new ArrowStreamReader(new ByteArrayReadableSeekableByteChannel(batch), allocator);
          ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
        Data.exportArrayStream(allocator, reader, stream);
        try (Dataset ds =
            Dataset.write().stream(stream).uri(uri).mode(WriteParams.WriteMode.CREATE).execute()) {
          // A range set together with comparedAgainstVersion must be rejected, not
          // silently dropped in favour of the comparison.
          IllegalArgumentException conflicting =
              Assertions.assertThrows(
                  IllegalArgumentException.class,
                  () ->
                      new DatasetDeltaBuilder(ds)
                          .comparedAgainstVersion(1L)
                          .withBeginVersion(1L)
                          .withEndVersion(1L)
                          .build());
          Assertions.assertTrue(
              conflicting.getMessage().contains("Cannot combine compared_against_version"),
              conflicting.getMessage());
          IllegalArgumentException halfRange =
              Assertions.assertThrows(
                  IllegalArgumentException.class,
                  () -> new DatasetDeltaBuilder(ds).withBeginVersion(1L).build());
          Assertions.assertTrue(
              halfRange
                  .getMessage()
                  .contains("Must specify both with_begin_version and with_end_version"),
              halfRange.getMessage());
        }
      }
    }
  }

  @Test
  public void testUpsertedRowsAndProjection(@TempDir Path tempDir) throws IOException {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      String uri = tempDir.resolve("delta_upserts").toString();
      Schema schema = idValSchema();

      // v1: create with three rows (stable row ids enabled).
      writeBatchToUri(
          allocator,
          schema,
          uri,
          WriteParams.WriteMode.CREATE,
          true,
          new int[] {1, 2, 3},
          new String[] {"a", "b", "c"});

      // v2: update id=2.
      try (Dataset base = Dataset.open(uri, allocator);
          Dataset updated =
              base.update(new UpdateParams(Map.of("val", "'b_v2'")).withWhere("id = 2"))
                  .getDataset()) {
        Assertions.assertEquals(2L, updated.version());
      }

      // v3: append id=4 and id=5.
      writeBatchToUri(
          allocator,
          schema,
          uri,
          WriteParams.WriteMode.APPEND,
          false,
          new int[] {4, 5},
          new String[] {"d", "e"});

      // v4: update id=4 (inserted and updated in range), v5: delete id=5 (inserted and deleted).
      try (Dataset base = Dataset.open(uri, allocator);
          Dataset updated =
              base.update(new UpdateParams(Map.of("val", "'d_v4'")).withWhere("id = 4"))
                  .getDataset()) {
        updated.delete("id = 5");
      }

      List<String> systemColumns =
          List.of("_rowid", "_row_created_at_version", "_row_last_updated_at_version");
      try (Dataset ds = Dataset.open(uri, allocator);
          DatasetDelta delta = ds.delta(1L, 5L)) {
        Assertions.assertEquals(5L, ds.version());
        try (ArrowReader reader = delta.getUpsertedRows()) {
          List<String> names = columnNames(reader);
          Assertions.assertEquals(
              List.of(
                  "id", "val", systemColumns.get(0), systemColumns.get(1), systemColumns.get(2)),
              names);
          Map<Integer, String> rows = readIdToValMap(reader);
          Assertions.assertEquals(Map.of(2, "b_v2", 4, "d_v4"), rows);
        }

        DeltaScanOptions idOnly = DeltaScanOptions.builder().columns(List.of("id")).build();
        try (ArrowReader reader = delta.getUpsertedRows(idOnly)) {
          Assertions.assertEquals(
              List.of("id", systemColumns.get(0), systemColumns.get(1), systemColumns.get(2)),
              columnNames(reader));
          List<Integer> ids = readIntColumn(reader, "id");
          Assertions.assertEquals(
              List.of(2, 4), ids.stream().sorted().collect(Collectors.toList()));
        }

        DeltaScanOptions metadataOnly = DeltaScanOptions.builder().columns(List.of()).build();
        try (ArrowReader reader = delta.getUpsertedRows(metadataOnly)) {
          Assertions.assertEquals(systemColumns, columnNames(reader));
          Assertions.assertEquals(2, countRows(reader));
        }

        DeltaScanOptions unknown = DeltaScanOptions.builder().columns(List.of("missing")).build();
        IllegalArgumentException unknownErr =
            Assertions.assertThrows(
                IllegalArgumentException.class, () -> delta.getUpsertedRows(unknown));
        Assertions.assertTrue(unknownErr.getMessage().contains("missing"));

        DeltaScanOptions duplicate =
            DeltaScanOptions.builder().columns(List.of("id", "id")).build();
        Assertions.assertThrows(
            IllegalArgumentException.class, () -> delta.getUpsertedRows(duplicate));

        Assertions.assertThrows(NullPointerException.class, () -> delta.getUpsertedRows(null));

        delta.close();
        IllegalArgumentException closedAll =
            Assertions.assertThrows(IllegalArgumentException.class, delta::getUpsertedRows);
        Assertions.assertTrue(closedAll.getMessage().contains("DatasetDelta is closed"));
        IllegalArgumentException closedProjected =
            Assertions.assertThrows(
                IllegalArgumentException.class, () -> delta.getUpsertedRows(idOnly));
        Assertions.assertTrue(closedProjected.getMessage().contains("DatasetDelta is closed"));
      }

      // Dataset without stable row IDs must reject getUpsertedRows().
      String noStableUri = tempDir.resolve("delta_upserts_no_stable").toString();
      writeBatchToUri(
          allocator,
          schema,
          noStableUri,
          WriteParams.WriteMode.CREATE,
          false,
          new int[] {1},
          new String[] {"a"});
      writeBatchToUri(
          allocator,
          schema,
          noStableUri,
          WriteParams.WriteMode.APPEND,
          false,
          new int[] {2},
          new String[] {"b"});
      try (Dataset ds = Dataset.open(noStableUri, allocator);
          DatasetDelta delta = ds.delta(1L, 2L)) {
        IllegalArgumentException err =
            Assertions.assertThrows(IllegalArgumentException.class, delta::getUpsertedRows);
        Assertions.assertTrue(err.getMessage().contains("stable row ids"), err.getMessage());
      }
    }
  }

  @Test
  public void testDateWindowAndNanosecondBoundaries(@TempDir Path tempDir) throws IOException {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      String uri = tempDir.resolve("delta_date_windows").toString();
      Schema schema = idValSchema();

      // v1: insert id=1.
      writeBatchToUri(
          allocator,
          schema,
          uri,
          WriteParams.WriteMode.CREATE,
          true,
          new int[] {1},
          new String[] {"a"});
      Instant t1;
      try (Dataset v1 = Dataset.open(uri, allocator)) {
        t1 = versionTimestamps(v1).get(1L);
      }

      waitForClockAdvance(t1);
      // v2: append id=2.
      writeBatchToUri(
          allocator,
          schema,
          uri,
          WriteParams.WriteMode.APPEND,
          false,
          new int[] {2},
          new String[] {"b"});
      Instant t2;
      try (Dataset v2 = Dataset.open(uri, allocator)) {
        t2 = versionTimestamps(v2).get(2L);
      }

      waitForClockAdvance(t2);
      // v3: update id=1.
      try (Dataset base = Dataset.open(uri, allocator);
          Dataset updated =
              base.update(new UpdateParams(Map.of("val", "'a_v3'")).withWhere("id = 1"))
                  .getDataset()) {
        Assertions.assertEquals(3L, updated.version());
      }
      Instant t3;
      try (Dataset v3 = Dataset.open(uri, allocator)) {
        t3 = versionTimestamps(v3).get(3L);
      }

      waitForClockAdvance(t3);
      // v4: append id=4.
      writeBatchToUri(
          allocator,
          schema,
          uri,
          WriteParams.WriteMode.APPEND,
          false,
          new int[] {4},
          new String[] {"d"});
      Instant t4;
      try (Dataset ds = Dataset.open(uri, allocator)) {
        t4 = versionTimestamps(ds).get(4L);
        Assertions.assertTrue(t1.isBefore(t2), "expected t1 < t2");
        Assertions.assertTrue(t2.isBefore(t3), "expected t2 < t3");
        Assertions.assertTrue(t3.isBefore(t4), "expected t3 < t4");

        // Exact commit boundaries [t2, t3] -> versions (1, 3].
        try (DatasetDelta delta =
            new DatasetDeltaBuilder(ds).withBeginDate(t2).withEndDate(t3).build()) {
          Assertions.assertEquals(2, delta.listTransactions().size());
          try (ArrowReader reader = delta.getUpsertedRows()) {
            Assertions.assertEquals(Map.of(1, "a_v3", 2, "b"), readIdToValMap(reader));
          }
        }

        // [t1, t2] covers (0, 2] (includes v1 and v2; id=1 is still "a" at v2).
        try (DatasetDelta delta =
            new DatasetDeltaBuilder(ds).withBeginDate(t1).withEndDate(t2).build()) {
          Assertions.assertEquals(2, delta.listTransactions().size());
          try (ArrowReader reader = delta.getUpsertedRows()) {
            Assertions.assertEquals(Map.of(1, "a", 2, "b"), readIdToValMap(reader));
          }
        }

        // 1-nanosecond shift past t1 excludes v1, resolving to (1, 2].
        try (DatasetDelta delta =
            new DatasetDeltaBuilder(ds)
                .withBeginDate(t1.plusNanos(1))
                .withEndDate(t2)
                .withExpectedBeginVersion(1)
                .withExpectedEndVersion(2)
                .build()) {
          Assertions.assertEquals(1, delta.listTransactions().size());
          try (ArrowReader reader = delta.getUpsertedRows()) {
            Assertions.assertEquals(Map.of(2, "b"), readIdToValMap(reader));
          }
        }

        try (DatasetDelta delta =
            new DatasetDeltaBuilder(ds).withBeginDate(t1).withExpectedBeginVersion(1).build()) {
          IllegalArgumentException error =
              Assertions.assertThrows(IllegalArgumentException.class, delta::listTransactions);
          Assertions.assertTrue(
              error.getMessage().contains("begin date resolved to version 0, expected 1"));
        }
        try (DatasetDelta delta =
            new DatasetDeltaBuilder(ds)
                .withBeginDate(t1)
                .withEndDate(t2)
                .withExpectedEndVersion(3)
                .build()) {
          IllegalArgumentException error =
              Assertions.assertThrows(IllegalArgumentException.class, delta::getInsertedRows);
          Assertions.assertTrue(
              error.getMessage().contains("end date resolved to version 2, expected 3"));
        }
        Assertions.assertThrows(
            IllegalArgumentException.class,
            () ->
                new DatasetDeltaBuilder(ds)
                    .comparedAgainstVersion(1)
                    .withExpectedEndVersion(1)
                    .build());

        // Narrow window strictly between v1 and v2 resolves to (1, 1] (empty).
        try (DatasetDelta delta =
            new DatasetDeltaBuilder(ds)
                .withBeginDate(t1.plusNanos(1))
                .withEndDate(t2.minusNanos(1))
                .build()) {
          Assertions.assertTrue(delta.listTransactions().isEmpty());
          try (ArrowReader reader = delta.getUpsertedRows()) {
            Assertions.assertEquals(0, countRows(reader));
          }
        }

        // Equal bounds at exact commit timestamp t2 cover (1, 2].
        try (DatasetDelta delta =
            new DatasetDeltaBuilder(ds).withBeginDate(t2).withEndDate(t2).build()) {
          Assertions.assertEquals(1, delta.listTransactions().size());
          try (ArrowReader reader = delta.getUpsertedRows()) {
            Assertions.assertEquals(Map.of(2, "b"), readIdToValMap(reader));
          }
        }

        // Equal bounds between commits are empty.
        Instant between = t1.plusNanos(1);
        try (DatasetDelta delta =
            new DatasetDeltaBuilder(ds).withBeginDate(between).withEndDate(between).build()) {
          Assertions.assertTrue(delta.listTransactions().isEmpty());
          try (ArrowReader reader = delta.getUpsertedRows()) {
            Assertions.assertEquals(0, countRows(reader));
          }
        }

        // Pre-1970 negative epoch bounds produce an empty delta cleanly.
        try (DatasetDelta delta =
            new DatasetDeltaBuilder(ds)
                .withBeginDate(Instant.ofEpochSecond(-1, 500_000_000))
                .withEndDate(Instant.EPOCH)
                .build()) {
          Assertions.assertTrue(delta.listTransactions().isEmpty());
          try (ArrowReader reader = delta.getUpsertedRows()) {
            Assertions.assertEquals(0, countRows(reader));
          }
        }

        // Open-ended withBeginDate on a pinned v1 handle sees external commits through v4.
        try (Dataset v1Handle = ds.checkoutVersion(1L);
            DatasetDelta delta =
                new DatasetDeltaBuilder(v1Handle).withBeginDate(t1.plusNanos(1)).build()) {
          Assertions.assertEquals(3, delta.listTransactions().size());
          try (ArrowReader reader = delta.getUpsertedRows()) {
            Assertions.assertEquals(Map.of(1, "a_v3", 2, "b", 4, "d"), readIdToValMap(reader));
          }
        }
      }
    }
  }

  @Test
  public void testDateWindowValidationAndErrors(@TempDir Path tempDir) throws IOException {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      String uri = tempDir.resolve("delta_date_validation").toString();
      Schema schema = idValSchema();
      writeBatchToUri(
          allocator,
          schema,
          uri,
          WriteParams.WriteMode.CREATE,
          true,
          new int[] {1, 2},
          new String[] {"a", "b"});

      Assertions.assertThrows(NullPointerException.class, () -> new DatasetDeltaBuilder(null));

      try (Dataset ds = Dataset.open(uri, allocator)) {
        Assertions.assertThrows(
            NullPointerException.class, () -> new DatasetDeltaBuilder(ds).withBeginDate(null));
        Assertions.assertThrows(
            NullPointerException.class, () -> new DatasetDeltaBuilder(ds).withEndDate(null));

        IllegalArgumentException minErr =
            Assertions.assertThrows(
                IllegalArgumentException.class,
                () ->
                    new DatasetDeltaBuilder(ds)
                        .withBeginDate(Instant.MIN)
                        .withEndDate(Instant.EPOCH)
                        .build());
        Assertions.assertTrue(
            minErr.getMessage().contains("supported timestamp range"), minErr.getMessage());

        IllegalArgumentException maxErr =
            Assertions.assertThrows(
                IllegalArgumentException.class,
                () ->
                    new DatasetDeltaBuilder(ds)
                        .withBeginDate(Instant.EPOCH)
                        .withEndDate(Instant.MAX)
                        .build());
        Assertions.assertTrue(
            maxErr.getMessage().contains("supported timestamp range"), maxErr.getMessage());

        Instant sample = Instant.ofEpochSecond(100, 1);
        IllegalArgumentException endOnly =
            Assertions.assertThrows(
                IllegalArgumentException.class,
                () -> new DatasetDeltaBuilder(ds).withEndDate(sample).build());
        Assertions.assertTrue(
            endOnly.getMessage().contains("Must specify with_begin_date when with_end_date"),
            endOnly.getMessage());

        IllegalArgumentException comparedAndDate =
            Assertions.assertThrows(
                IllegalArgumentException.class,
                () ->
                    new DatasetDeltaBuilder(ds)
                        .comparedAgainstVersion(1L)
                        .withBeginDate(sample)
                        .build());
        Assertions.assertTrue(
            comparedAndDate.getMessage().contains("Cannot combine compared_against_version"),
            comparedAndDate.getMessage());

        IllegalArgumentException versionRangeAndBeginDate =
            Assertions.assertThrows(
                IllegalArgumentException.class,
                () ->
                    new DatasetDeltaBuilder(ds)
                        .withBeginVersion(1L)
                        .withEndVersion(1L)
                        .withBeginDate(sample)
                        .build());
        Assertions.assertTrue(
            versionRangeAndBeginDate.getMessage().contains("Invalid combination of parameters"),
            versionRangeAndBeginDate.getMessage());

        Assertions.assertThrows(
            IllegalArgumentException.class,
            () -> new DatasetDeltaBuilder(ds).withBeginVersion(1L).withEndDate(sample).build());

        // 1-nanosecond reversal succeeds at build() and fails on every accessor.
        try (DatasetDelta reversed =
            new DatasetDeltaBuilder(ds)
                .withBeginDate(Instant.ofEpochSecond(100, 2))
                .withEndDate(Instant.ofEpochSecond(100, 1))
                .build()) {
          assertReversedDateError(
              Assertions.assertThrows(IllegalArgumentException.class, reversed::listTransactions));
          assertReversedDateError(
              Assertions.assertThrows(IllegalArgumentException.class, reversed::getInsertedRows));
          assertReversedDateError(
              Assertions.assertThrows(IllegalArgumentException.class, reversed::getUpdatedRows));
          assertReversedDateError(
              Assertions.assertThrows(IllegalArgumentException.class, reversed::getUpsertedRows));
          assertReversedDateError(
              Assertions.assertThrows(IllegalArgumentException.class, reversed::getDeletedRowIds));
        }

        // Pre-1970 1-nanosecond reversal also fails without losing negative-epoch precision.
        try (DatasetDelta negReversed =
            new DatasetDeltaBuilder(ds)
                .withBeginDate(Instant.ofEpochSecond(-1, 500_000_000))
                .withEndDate(Instant.ofEpochSecond(-1, 499_999_999))
                .build()) {
          assertReversedDateError(
              Assertions.assertThrows(
                  IllegalArgumentException.class, negReversed::listTransactions));
        }
      }

      Dataset closedDs = Dataset.open(uri, allocator);
      closedDs.close();
      IllegalArgumentException closedErr =
          Assertions.assertThrows(
              IllegalArgumentException.class,
              () -> new DatasetDeltaBuilder(closedDs).withBeginDate(Instant.EPOCH).build());
      Assertions.assertTrue(
          closedErr.getMessage().contains("Dataset is closed"), closedErr.getMessage());
    }
  }

  private static Schema idValSchema() {
    return new Schema(
        Arrays.asList(
            Field.notNullable("id", new ArrowType.Int(32, true)),
            Field.nullable("val", ArrowType.Utf8.INSTANCE)));
  }

  private static void writeBatchToUri(
      RootAllocator allocator,
      Schema schema,
      String uri,
      WriteParams.WriteMode mode,
      boolean enableStableRowIds,
      int[] ids,
      String[] vals)
      throws IOException {
    byte[] batch = writeBatch(allocator, schema, ids, vals);
    try (ArrowStreamReader reader =
            new ArrowStreamReader(new ByteArrayReadableSeekableByteChannel(batch), allocator);
        ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
      Data.exportArrayStream(allocator, reader, stream);
      WriteDatasetBuilder builder = Dataset.write().stream(stream).uri(uri).mode(mode);
      if (enableStableRowIds) {
        builder.enableStableRowIds(true);
      }
      builder.execute().close();
    }
  }

  private static Map<Long, Instant> versionTimestamps(Dataset ds) {
    Map<Long, Instant> timestamps = new HashMap<>();
    for (Version version : ds.listVersions()) {
      timestamps.put(version.getId(), version.getDataTime().toInstant());
    }
    return timestamps;
  }

  private static void waitForClockAdvance(Instant after) {
    Instant target = after.plusMillis(1);
    Instant deadline = Instant.now().plusSeconds(2);
    while (!Instant.now().isAfter(target) && Instant.now().isBefore(deadline)) {
      LockSupport.parkNanos(1_000_000L);
    }
  }

  private static List<String> columnNames(ArrowReader reader) throws IOException {
    return reader.getVectorSchemaRoot().getSchema().getFields().stream()
        .map(Field::getName)
        .collect(Collectors.toList());
  }

  private static Map<Integer, String> readIdToValMap(ArrowReader reader) throws IOException {
    Map<Integer, String> rows = new HashMap<>();
    while (reader.loadNextBatch()) {
      VectorSchemaRoot root = reader.getVectorSchemaRoot();
      IntVector idVec = (IntVector) root.getVector("id");
      VarCharVector valVec = (VarCharVector) root.getVector("val");
      for (int i = 0; i < root.getRowCount(); i++) {
        String val = new String(valVec.get(i), StandardCharsets.UTF_8);
        Assertions.assertNull(
            rows.put(idVec.get(i), val), "duplicate id in delta output: " + idVec.get(i));
      }
    }
    return rows;
  }

  private static List<Integer> readIntColumn(ArrowReader reader, String name) throws IOException {
    List<Integer> values = new ArrayList<>();
    while (reader.loadNextBatch()) {
      VectorSchemaRoot root = reader.getVectorSchemaRoot();
      IntVector vec = (IntVector) root.getVector(name);
      for (int i = 0; i < root.getRowCount(); i++) {
        values.add(vec.get(i));
      }
    }
    return values;
  }

  private static int countRows(ArrowReader reader) throws IOException {
    int total = 0;
    while (reader.loadNextBatch()) {
      total += reader.getVectorSchemaRoot().getRowCount();
    }
    return total;
  }

  private static void assertReversedDateError(IllegalArgumentException error) {
    Assertions.assertTrue(
        error.getMessage().contains("begin date")
            && error.getMessage().contains("is newer than end date"),
        error.getMessage());
  }

  /** Serialize a single Arrow batch with the given schema and (id, string) pairs. */
  private static byte[] writeBatch(RootAllocator allocator, Schema schema, int[] ids, String[] vals)
      throws IOException {
    Assertions.assertEquals(ids.length, vals.length, "ids and vals must align");
    VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
    try {
      root.allocateNew();
      IntVector idVec = (IntVector) root.getVector("id");
      VarCharVector valVec = (VarCharVector) root.getVector(1);
      for (int i = 0; i < ids.length; i++) {
        idVec.setSafe(i, ids[i]);
        valVec.setSafe(i, vals[i].getBytes(java.nio.charset.StandardCharsets.UTF_8));
      }
      root.setRowCount(ids.length);
      ByteArrayOutputStream out = new ByteArrayOutputStream();
      try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
        writer.start();
        writer.writeBatch();
        writer.end();
      }
      return out.toByteArray();
    } finally {
      root.close();
    }
  }
}
