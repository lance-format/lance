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

import org.lance.ipc.LanceScanner;
import org.lance.operation.Overwrite;
import org.lance.schema.LanceField;
import org.lance.schema.LanceSchema;

import com.google.common.collect.ImmutableMap;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.TimeStampVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.types.FloatingPointPrecision;
import org.apache.arrow.vector.types.TimeUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Writing a fragment with a target schema given as an Arrow schema with Lance field IDs, which is
 * what a distributed writer uses to ship the schema of a pinned version to its tasks.
 */
public class FragmentWriteArrowSchemaTest {

  @TempDir static Path tempDir;

  @Test
  public void writesWithTheFieldIdsOfTheTargetVersion() throws Exception {
    String uri = createTable("ids");
    try (Dataset dataset = Dataset.open().uri(uri).build()) {
      dataset.addColumns(Arrays.asList(Field.nullable("c", new ArrowType.Int(32, true))));
    }

    Schema target;
    try (Dataset dataset = Dataset.open().uri(uri).build()) {
      LanceSchema lanceSchema = dataset.getLanceSchema();
      assertEquals(Arrays.asList(0, 1, 2), ids(lanceSchema));
      target = lanceSchema.asArrowSchemaWithFieldIds();
      assertTrue(target.getFields().get(2).getMetadata().containsKey("lance:field_id"));
    }

    try (BufferAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      List<FragmentMetadata> fragments =
          write(allocator, uri, intSchema("a", "b", "c"), target, new int[] {1, 10, 100});
      commit(uri, fragments);
    }

    assertEquals(Arrays.asList(1, 10, 100), readRow(uri));
  }

  /**
   * A schema built from the column names alone gets fresh positional IDs. They only match the
   * target when its IDs happen to be {@code 0..n-1}: after dropping a column the remaining {@code
   * b} keeps its ID {@code 1}, while the writer assigns {@code 0}, and the written row reads back
   * as a null {@code b}. Carrying the target IDs, as in the first test, avoids this.
   */
  @Test
  public void withoutFieldIdsTheDataLandsUnderAnotherField() throws Exception {
    String uri = createTable("ids-not-contiguous");
    try (Dataset dataset = Dataset.open().uri(uri).build()) {
      dataset.dropColumns(Arrays.asList("a"));
    }
    Schema target;
    try (Dataset dataset = Dataset.open().uri(uri).build()) {
      LanceSchema lanceSchema = dataset.getLanceSchema();
      assertEquals(Arrays.asList(1), ids(lanceSchema), "b keeps the id it had before the drop");
      target = lanceSchema.asArrowSchemaWithFieldIds();
    }

    try (BufferAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      commit(uri, write(allocator, uri, intSchema("b"), null, new int[] {10}));
      commit(uri, write(allocator, uri, intSchema("b"), target, new int[] {20}));
    }

    assertEquals(Arrays.asList(null, 20), readColumn(uri, "b"));
  }

  /**
   * The conversion back to a Lance schema keeps the field IDs, the nested structure and the field
   * metadata, so a schema that went through Arrow IPC bytes writes the same fragments as one read
   * from the dataset.
   */
  @Test
  public void keptTheFieldIdsOfNestedColumns() throws Exception {
    String uri = createTable("nested-ids");
    try (Dataset dataset = Dataset.open().uri(uri).build()) {
      dataset.addColumns(
          Arrays.asList(
              new Field(
                  "s",
                  FieldType.nullable(ArrowType.Struct.INSTANCE),
                  Arrays.asList(Field.nullable("x", new ArrowType.Int(64, true)))),
              new Field(
                  "l",
                  FieldType.nullable(new ArrowType.List()),
                  Arrays.asList(Field.nullable("item", new ArrowType.Utf8())))));
    }

    try (Dataset dataset = Dataset.open().uri(uri).build()) {
      LanceSchema expected = dataset.getLanceSchema();
      Schema serialized = expected.asArrowSchemaWithFieldIds();
      Schema overTheWire =
          Schema.deserializeMessage(ByteBuffer.wrap(serialized.serializeAsMessage()));

      LanceSchema actual = LanceSchema.fromArrowSchemaWithFieldIds(overTheWire);

      assertEquals(ids(expected), ids(actual));
      assertEquals(expected.asArrowSchemaWithFieldIds(), actual.asArrowSchemaWithFieldIds());
    }
  }

  /** A field without an ID cannot address the target dataset, so it is rejected, not guessed. */
  @Test
  public void rejectsFieldsWithoutAFieldId() {
    Schema withoutIds = intSchema("a", "b");
    IllegalArgumentException e =
        assertThrows(
            IllegalArgumentException.class,
            () -> LanceSchema.fromArrowSchemaWithFieldIds(withoutIds));
    assertTrue(e.getMessage().contains("Field 'a'"), e.getMessage());
    assertTrue(e.getMessage().contains("lance:field_id"), e.getMessage());
  }

  @Test
  public void rejectsAFieldIdThatIsNotAnInteger() {
    Schema schema =
        new Schema(
            Arrays.asList(
                new Field(
                    "a",
                    new FieldType(
                        true,
                        new ArrowType.Int(32, true),
                        null,
                        ImmutableMap.of("lance:field_id", "first")),
                    null)),
            null);
    IllegalArgumentException e =
        assertThrows(
            IllegalArgumentException.class, () -> LanceSchema.fromArrowSchemaWithFieldIds(schema));
    assertTrue(e.getMessage().contains("non-integer"), e.getMessage());
    assertTrue(e.getMessage().contains("first"), e.getMessage());
  }

  /**
   * A vector column round-trips through the same metadata even though its dimension lives in the
   * Arrow type: the item field must not be synthesized twice on the way back.
   */
  @Test
  public void keptAFixedSizeListColumnUnchanged() throws Exception {
    String uri = createTable("vector-ids");
    try (Dataset dataset = Dataset.open().uri(uri).build()) {
      dataset.addColumns(
          new Schema(
              Arrays.asList(
                  new Field(
                      "v",
                      FieldType.nullable(new ArrowType.FixedSizeList(4)),
                      Arrays.asList(
                          Field.nullable(
                              "item",
                              new ArrowType.FloatingPoint(FloatingPointPrecision.SINGLE))))),
              null));
    }

    try (Dataset dataset = Dataset.open().uri(uri).build()) {
      LanceSchema expected = dataset.getLanceSchema();
      Schema overTheWire =
          Schema.deserializeMessage(
              ByteBuffer.wrap(expected.asArrowSchemaWithFieldIds().serializeAsMessage()));

      LanceSchema actual = LanceSchema.fromArrowSchemaWithFieldIds(overTheWire);

      assertEquals(ids(expected), ids(actual));
      assertEquals(expected.asArrowSchemaWithFieldIds(), actual.asArrowSchemaWithFieldIds());
    }
  }

  /**
   * A fixed-size list of fixed-size lists, whose item field the Arrow exporter synthesizes
   * recursively, survives the same round trip instead of being rejected as an unsupported item
   * type.
   */
  @Test
  public void keptANestedFixedSizeListColumnUnchanged() throws Exception {
    String uri = createTable("nested-vector-ids");
    try (Dataset dataset = Dataset.open().uri(uri).build()) {
      dataset.addColumns(
          new Schema(
              Arrays.asList(
                  new Field(
                      "m",
                      FieldType.nullable(new ArrowType.FixedSizeList(2)),
                      Arrays.asList(
                          new Field(
                              "item",
                              FieldType.nullable(new ArrowType.FixedSizeList(3)),
                              Arrays.asList(
                                  Field.nullable(
                                      "item",
                                      new ArrowType.FloatingPoint(
                                          FloatingPointPrecision.SINGLE))))))),
              null));
    }

    try (Dataset dataset = Dataset.open().uri(uri).build()) {
      LanceSchema expected = dataset.getLanceSchema();
      Schema overTheWire =
          Schema.deserializeMessage(
              ByteBuffer.wrap(expected.asArrowSchemaWithFieldIds().serializeAsMessage()));

      LanceSchema actual = LanceSchema.fromArrowSchemaWithFieldIds(overTheWire);

      assertEquals(ids(expected), ids(actual));
      assertEquals(expected.asArrowSchemaWithFieldIds(), actual.asArrowSchemaWithFieldIds());
    }
  }

  @Test
  public void keepsTimestampsWithoutATimezone() {
    String uri = tempDir.resolve("timestamp-types.lance").toString();
    List<Field> fields = new ArrayList<>();
    for (TimeUnit unit : TimeUnit.values()) {
      fields.add(Field.nullable("naive_" + unit, new ArrowType.Timestamp(unit, null)));
      fields.add(Field.nullable("utc_" + unit, new ArrowType.Timestamp(unit, "UTC")));
    }
    fields.add(
        new Field(
            "list",
            FieldType.nullable(ArrowType.List.INSTANCE),
            Arrays.asList(
                Field.nullable("item", new ArrowType.Timestamp(TimeUnit.MICROSECOND, null)))));
    Schema schema = new Schema(fields);

    try (BufferAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset = Dataset.write().allocator(allocator).uri(uri).schema(schema).execute();
        Transaction transaction = dataset.readTransaction().get()) {
      assertEquals(schema, dataset.getSchema());
      assertEquals(schema, dataset.getLanceSchema().asArrowSchema());
      assertEquals(schema, ((Overwrite) transaction.operation()).schema());
    }
  }

  @Test
  public void writesTimestampsWithTheSchemaOfTheTable() throws Exception {
    String uri = tempDir.resolve("timestamp-write.lance").toString();
    Schema schema =
        new Schema(
            Arrays.asList(
                Field.nullable("ts", new ArrowType.Timestamp(TimeUnit.MICROSECOND, null))));
    try (BufferAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      Schema tableSchema;
      try (Dataset dataset =
          Dataset.write().allocator(allocator).uri(uri).schema(schema).execute()) {
        tableSchema = dataset.getLanceSchema().asArrowSchema();
      }

      try (VectorSchemaRoot root = VectorSchemaRoot.create(tableSchema, allocator)) {
        root.allocateNew();
        ((TimeStampVector) root.getVector("ts")).setSafe(0, 1_000_000L);
        root.setRowCount(1);
        commit(uri, Fragment.write().datasetUri(uri).allocator(allocator).data(root).execute());
      }

      try (Dataset dataset = Dataset.open().uri(uri).build()) {
        assertEquals(1, dataset.countRows("ts = timestamp '1970-01-01 00:00:01'"));
      }
    }
  }

  private static Schema intSchema(String... names) {
    return new Schema(
        Arrays.stream(names)
            .map(name -> Field.nullable(name, new ArrowType.Int(32, true)))
            .collect(Collectors.toList()),
        null);
  }

  private static String createTable(String name) {
    String uri = tempDir.resolve(name + ".lance").toString();
    Schema schema = intSchema("a", "b");
    try (BufferAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      Dataset.write().allocator(allocator).uri(uri).schema(schema).execute().close();
    }
    return uri;
  }

  private static List<FragmentMetadata> write(
      BufferAllocator allocator, String uri, Schema dataSchema, Schema targetSchema, int[] values) {
    WriteFragmentBuilder builder =
        Fragment.write()
            .datasetUri(uri)
            .allocator(allocator)
            .writeParams(new WriteParams.Builder().build());
    if (targetSchema != null) {
      builder.schema(targetSchema);
    }
    try (VectorSchemaRoot root = VectorSchemaRoot.create(dataSchema, allocator)) {
      root.allocateNew();
      List<IntVector> vectors = new ArrayList<>();
      for (int i = 0; i < dataSchema.getFields().size(); i++) {
        vectors.add((IntVector) root.getVector(i));
      }
      int rows = values.length / vectors.size();
      for (int row = 0; row < rows; row++) {
        for (int column = 0; column < vectors.size(); column++) {
          vectors.get(column).setSafe(row, values[row * vectors.size() + column]);
        }
      }
      root.setRowCount(rows);
      return builder.data(root).execute();
    }
  }

  private static void commit(String uri, List<FragmentMetadata> fragments) {
    try (BufferAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset = Dataset.open().uri(uri).build();
        Dataset committed =
            Dataset.commit(
                allocator,
                uri,
                new FragmentOperation.Append(fragments),
                Optional.of(dataset.version()))) {}
  }

  /** The values of the only row of the table, in column order, or null for a null value. */
  private static List<Integer> readRow(String uri) throws Exception {
    try (Dataset dataset = Dataset.open().uri(uri).build();
        LanceScanner scanner = dataset.newScan();
        org.apache.arrow.vector.ipc.ArrowReader reader = scanner.scanBatches()) {
      List<Integer> row = new ArrayList<>();
      while (reader.loadNextBatch()) {
        VectorSchemaRoot batch = reader.getVectorSchemaRoot();
        for (int column = 0; column < batch.getFieldVectors().size(); column++) {
          IntVector vector = (IntVector) batch.getVector(column);
          row.add(vector.isNull(0) ? null : vector.get(0));
        }
      }
      return row;
    }
  }

  /** Every value of one column, in row order, or null for a null value. */
  private static List<Integer> readColumn(String uri, String column) throws Exception {
    try (Dataset dataset = Dataset.open().uri(uri).build();
        LanceScanner scanner = dataset.newScan();
        org.apache.arrow.vector.ipc.ArrowReader reader = scanner.scanBatches()) {
      List<Integer> values = new ArrayList<>();
      while (reader.loadNextBatch()) {
        IntVector vector = (IntVector) reader.getVectorSchemaRoot().getVector(column);
        for (int i = 0; i < vector.getValueCount(); i++) {
          values.add(vector.isNull(i) ? null : vector.get(i));
        }
      }
      return values;
    }
  }

  private static List<Integer> ids(LanceSchema schema) {
    return schema.fields().stream().map(LanceField::getId).collect(Collectors.toList());
  }
}
