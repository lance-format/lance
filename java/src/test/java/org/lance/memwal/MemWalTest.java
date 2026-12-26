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
package org.lance.memwal;

import org.lance.Dataset;
import org.lance.LanceConstants;
import org.lance.index.DistanceType;
import org.lance.index.IndexBuildProgress;
import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexType;
import org.lance.index.scalar.ScalarIndexParams;
import org.lance.index.vector.VectorIndexParams;
import org.lance.ipc.LanceScanner;
import org.lance.merge.MergeInsertParams;
import org.lance.merge.MergeInsertResult;
import org.lance.schema.LanceSchema;
import org.lance.util.JsonFields;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.DecimalVector;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.Float4Vector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.SmallIntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.complex.FixedSizeListVector;
import org.apache.arrow.vector.complex.StructVector;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.FloatingPointPrecision;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.DictionaryEncoding;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.math.BigDecimal;
import java.nio.channels.Channels;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFileAttributeView;
import java.nio.file.attribute.PosixFilePermission;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Integration tests for the MemWAL Java bindings, mirroring python/python/tests/test_mem_wal.py.
 */
public class MemWalTest {
  private static final Map<String, String> PK_META =
      Collections.singletonMap("lance-schema:unenforced-primary-key", "true");

  private static final Schema LOOKUP_SCHEMA =
      new Schema(
          Arrays.asList(
              new Field(
                  "id", new FieldType(false, new ArrowType.Int(64, true), null, PK_META), null),
              Field.nullable("name", new ArrowType.Utf8())));
  private static final Schema APPEND_ONLY_SCHEMA =
      new Schema(
          Arrays.asList(
              new Field(
                  "id",
                  new FieldType(false, new ArrowType.Int(64, true), null, Collections.emptyMap()),
                  null),
              Field.nullable("name", new ArrowType.Utf8())));

  /** Build a single-batch root where {@code name = "{prefix}_{id}"}. */
  private static VectorSchemaRoot lookupRoot(BufferAllocator allocator, long[] ids, String prefix) {
    VectorSchemaRoot root = VectorSchemaRoot.create(LOOKUP_SCHEMA, allocator);
    BigIntVector idVector = (BigIntVector) root.getVector("id");
    VarCharVector nameVector = (VarCharVector) root.getVector("name");
    idVector.allocateNew(ids.length);
    nameVector.allocateNew();
    for (int i = 0; i < ids.length; i++) {
      idVector.set(i, ids[i]);
      nameVector.setSafe(i, (prefix + "_" + ids[i]).getBytes(StandardCharsets.UTF_8));
    }
    root.setRowCount(ids.length);
    return root;
  }

  /** Build a single-batch root carrying only the {@code id} primary key, for deletes. */
  private static VectorSchemaRoot keysRoot(BufferAllocator allocator, long[] ids) {
    VectorSchemaRoot root =
        VectorSchemaRoot.create(
            new Schema(
                Collections.singletonList(Field.nullable("id", new ArrowType.Int(64, true)))),
            allocator);
    BigIntVector idVector = (BigIntVector) root.getVector("id");
    idVector.allocateNew(ids.length);
    for (int i = 0; i < ids.length; i++) {
      idVector.set(i, ids[i]);
    }
    root.setRowCount(ids.length);
    return root;
  }

  /** Build a single-batch append-only root without primary-key metadata. */
  private static VectorSchemaRoot appendOnlyRoot(
      BufferAllocator allocator, long[] ids, String prefix) {
    VectorSchemaRoot root = VectorSchemaRoot.create(APPEND_ONLY_SCHEMA, allocator);
    BigIntVector idVector = (BigIntVector) root.getVector("id");
    VarCharVector nameVector = (VarCharVector) root.getVector("name");
    idVector.allocateNew(ids.length);
    nameVector.allocateNew();
    for (int i = 0; i < ids.length; i++) {
      idVector.set(i, ids[i]);
      nameVector.setSafe(i, (prefix + "_" + ids[i]).getBytes(StandardCharsets.UTF_8));
    }
    root.setRowCount(ids.length);
    return root;
  }

  /** Wrap an in-memory root into an {@link ArrowReader} via the Arrow IPC stream format. */
  private static ArrowReader toReader(BufferAllocator allocator, VectorSchemaRoot root)
      throws Exception {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, Channels.newChannel(out))) {
      writer.start();
      writer.writeBatch();
      writer.end();
    }
    return new ArrowStreamReader(new ByteArrayInputStream(out.toByteArray()), allocator);
  }

  /** Write a base dataset of `(id, name)` rows at {@code path}. */
  private static Dataset writeLookupDataset(
      BufferAllocator allocator, String path, long[] ids, String prefix) throws Exception {
    try (VectorSchemaRoot root = lookupRoot(allocator, ids, prefix);
        ArrowReader reader = toReader(allocator, root)) {
      return Dataset.write().allocator(allocator).reader(reader).uri(path).execute();
    }
  }

  /** Write an append-only base dataset of `(id, name)` rows at {@code path}. */
  private static Dataset writeAppendOnlyDataset(
      BufferAllocator allocator, String path, long[] ids, String prefix) throws Exception {
    try (VectorSchemaRoot root = appendOnlyRoot(allocator, ids, prefix);
        ArrowReader reader = toReader(allocator, root)) {
      return Dataset.write().allocator(allocator).reader(reader).uri(path).execute();
    }
  }

  /**
   * Stage a <em>faithful</em> SSTable at {@code genPath}: the Lance dataset plus its primary-key
   * dedup sidecar ({@code _pk_index/}), mirroring what production flush emits. The LSM scanner's
   * cross-generation block-list opens the sidecar, so a dataset alone (no sidecar) is not a state
   * production produces. Mirrors the Python {@code _write_sstable} test helper.
   */
  private static void writeSsTable(
      BufferAllocator allocator, String genPath, long[] ids, String prefix) throws Exception {
    writeLookupDataset(allocator, genPath, ids, prefix).close();
    try (VectorSchemaRoot root = lookupRoot(allocator, ids, prefix);
        ArrowReader reader = toReader(allocator, root);
        ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
      Data.exportArrayStream(allocator, reader, stream);
      nativeWritePkSidecar(genPath, stream.memoryAddress(), Collections.singletonList("id"));
    }
  }

  /**
   * Test-support native: write the primary-key dedup sidecar for an SSTable dataset already staged
   * at {@code genPath}. See {@link #writeSsTable}.
   */
  private static native void nativeWritePkSidecar(
      String genPath, long streamAddress, List<String> pkColumns);

  private static native ShardSnapshot nativeReadShardSnapshot(Dataset dataset, String shardId);

  private static void assertPublishedRows(
      BufferAllocator allocator,
      String path,
      String shardId,
      int sstables,
      Map<Long, String> expectedRows)
      throws Exception {
    try (Dataset reopened = Dataset.open(path, allocator)) {
      ShardSnapshot snapshot = nativeReadShardSnapshot(reopened, shardId);
      assertEquals(sstables, snapshot.sstables().size());
      try (LsmScanner scanner = LsmScanner.fromSnapshots(reopened, List.of(snapshot));
          ArrowReader reader = scanner.scanBatches()) {
        assertEquals(expectedRows, readByName(reader));
      }
      try (LanceScanner scanner = reopened.newScan();
          ArrowReader reader = scanner.scanBatches()) {
        assertEquals(Map.of(0L, "base_0"), readByName(reader));
      }
    }
  }

  private static void putLookupRow(ShardWriter writer, BufferAllocator allocator, long id)
      throws Exception {
    try (VectorSchemaRoot root = lookupRoot(allocator, new long[] {id}, "writer");
        ArrowReader reader = toReader(allocator, root)) {
      writer.put(reader);
    }
  }

  /** Read an LSM scanner fully into an {@code id -> name} map. */
  private static Map<Long, String> readByName(ArrowReader reader) throws Exception {
    Map<Long, String> byId = new HashMap<>();
    while (reader.loadNextBatch()) {
      VectorSchemaRoot root = reader.getVectorSchemaRoot();
      BigIntVector idVector = (BigIntVector) root.getVector("id");
      VarCharVector nameVector = (VarCharVector) root.getVector("name");
      for (int i = 0; i < root.getRowCount(); i++) {
        byId.put(idVector.get(i), new String(nameVector.get(i), StandardCharsets.UTF_8));
      }
    }
    return byId;
  }

  @Test
  void testMemWalIndexDetailsNoneBeforeInit(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {1, 2, 3}, "base")) {
      assertFalse(dataset.memWalIndexDetails().isPresent());
    }
  }

  @Test
  void testInitializeMemWalUnsharded(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {1, 2, 3}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams().withUnsharded());

      Optional<MemWalIndexDetails> details = dataset.memWalIndexDetails();
      assertTrue(details.isPresent());
      // Naming no index is how "every index the table has" is expressed, so the
      // flag is the only thing separating it from maintaining nothing.
      assertEquals(Collections.emptyList(), details.get().maintainedIndexes());
      assertTrue(details.get().maintainAllIndexes());
    }
  }

  @Test
  void testInitializeMemWalBucketShardingWithoutPrimaryKey(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("append_only").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeAppendOnlyDataset(allocator, path, new long[] {1, 2, 3}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams().withBucketSharding("id", 4));

      Optional<MemWalIndexDetails> details = dataset.memWalIndexDetails();
      assertTrue(details.isPresent());
      assertEquals(4L, details.get().numShards());
      ShardingField field = details.get().shardingSpecs().get(0).fields().get(0);
      assertEquals("bucket", field.transform().get());
      assertEquals("4", field.parameters().get("num_buckets"));
    }
  }

  @Test
  void testInitializeMemWalBucketShardingUsesConfiguredColumn(@TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("base").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {1, 2, 3}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams().withBucketSharding("name", 4));

      MemWalIndexDetails details = dataset.memWalIndexDetails().get();
      ShardingField field = details.shardingSpecs().get(0).fields().get(0);
      int nameFieldId =
          dataset.getLanceSchema().fields().stream()
              .filter(f -> f.getName().equals("name"))
              .findFirst()
              .get()
              .getId();
      assertEquals("bucket", field.transform().get());
      assertEquals(nameFieldId, field.sourceIds().get(0));
    }
  }

  @Test
  void testShardingEvaluatorStructChild() throws Exception {
    ArrowType.Int int32 = new ArrowType.Int(32, true);
    Field key =
        new Field("key", new FieldType(true, int32, null, Map.of("lance:field_id", "7")), null);
    Field parent =
        new Field(
            "s",
            new FieldType(true, ArrowType.Struct.INSTANCE, null, Map.of("lance:field_id", "3")),
            List.of(key));
    Field region =
        new Field("region", new FieldType(true, int32, null, Map.of("lance:field_id", "1")), null);
    LanceSchema table =
        LanceSchema.fromArrowSchemaWithFieldIds(new Schema(List.of(parent, region)));
    ShardingSpec spec =
        new ShardingSpec(
            1,
            List.of(
                new ShardingField("value", List.of(7), "identity", null, "int32", Map.of()),
                new ShardingField(
                    "bucket", List.of(7), "bucket", null, "int32", Map.of("num_buckets", "8")),
                new ShardingField("region", List.of(1), "identity", null, "int32", Map.of())));

    // The input has an unrelated top-level column with the same dotted name.
    Schema input =
        new Schema(
            List.of(
                table.asArrowSchema().findField("s"),
                Field.nullable("region", int32),
                Field.nullable("s.key", int32)));
    try (BufferAllocator allocator = new RootAllocator();
        VectorSchemaRoot root = VectorSchemaRoot.create(input, allocator)) {
      root.allocateNew();
      StructVector s = (StructVector) root.getVector("s");
      IntVector child = s.getChild("key", IntVector.class);
      s.setIndexDefined(0);
      child.setSafe(0, 1);
      s.setNull(1);
      child.setSafe(1, 2);
      IntVector regions = (IntVector) root.getVector("region");
      regions.setSafe(0, 10);
      regions.setSafe(1, 20);
      IntVector literal = (IntVector) root.getVector("s.key");
      literal.setSafe(0, 98);
      literal.setSafe(1, 99);
      root.setRowCount(2);

      try (ArrowReader reader = ShardingEvaluator.evaluate(allocator, root, spec, table)) {
        assertTrue(reader.loadNextBatch());
        VectorSchemaRoot result = reader.getVectorSchemaRoot();
        IntVector values = (IntVector) result.getVector("value");
        IntVector buckets = (IntVector) result.getVector("bucket");
        assertEquals(1, values.get(0));
        assertTrue(values.isNull(1));
        assertEquals(2, buckets.get(0));
        assertEquals(0, buckets.get(1));
        assertEquals(20, ((IntVector) result.getVector("region")).get(1));
      }

      try (RootAllocator other = new RootAllocator();
          VectorSchemaRoot foreign = VectorSchemaRoot.create(input, other)) {
        foreign.allocateNew();
        foreign.setRowCount(1);
        long base = allocator.getAllocatedMemory();
        assertThrows(
            IllegalArgumentException.class,
            () -> ShardingEvaluator.evaluate(allocator, foreign, spec));
        assertThrows(
            RuntimeException.class, () -> ShardingEvaluator.evaluate(allocator, root, spec));
        assertEquals(base, allocator.getAllocatedMemory());
      }
    }
  }

  @Test
  void testShardingEvaluatorBucketAndIdentity(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("append_only").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeAppendOnlyDataset(allocator, path, new long[] {1}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams().withBucketSharding("id", 4));
      ShardingSpec bucketSpec = dataset.memWalIndexDetails().get().shardingSpecs().get(0);
      ShardingField bucketField = bucketSpec.fields().get(0);

      try (VectorSchemaRoot root = appendOnlyRoot(allocator, new long[] {1, 2, 3}, "eval");
          ArrowReader reader =
              ShardingEvaluator.evaluate(allocator, root, bucketSpec, dataset.getLanceSchema())) {
        assertTrue(reader.loadNextBatch());
        VectorSchemaRoot result = reader.getVectorSchemaRoot();
        IntVector buckets = (IntVector) result.getVector(bucketField.fieldId());
        assertEquals(3, result.getRowCount());
        assertEquals(0, buckets.get(0));
        assertEquals(0, buckets.get(1));
        assertEquals(3, buckets.get(2));
        assertFalse(reader.loadNextBatch());
      }

      int nameFieldId =
          dataset.getLanceSchema().fields().stream()
              .filter(f -> f.getName().equals("name"))
              .findFirst()
              .get()
              .getId();
      ShardingSpec identitySpec =
          new ShardingSpec(
              7,
              Collections.singletonList(
                  new ShardingField(
                      "name_identity",
                      Collections.singletonList(nameFieldId),
                      "identity",
                      null,
                      "utf8",
                      Collections.emptyMap())));
      try (VectorSchemaRoot root = appendOnlyRoot(allocator, new long[] {1}, "eval");
          ArrowReader reader =
              ShardingEvaluator.evaluate(allocator, root, identitySpec, dataset.getLanceSchema())) {
        assertTrue(reader.loadNextBatch());
        VarCharVector names =
            (VarCharVector) reader.getVectorSchemaRoot().getVector("name_identity");
        assertEquals("eval_1", new String(names.get(0), StandardCharsets.UTF_8));
        assertFalse(reader.loadNextBatch());
      }

      Map<String, String> stringBucketParameters = new HashMap<>();
      stringBucketParameters.put("column", "key");
      stringBucketParameters.put("num_buckets", "8");
      ShardingSpec stringBucketSpec =
          new ShardingSpec(
              8,
              Collections.singletonList(
                  new ShardingField(
                      "key_bucket",
                      Collections.emptyList(),
                      "bucket",
                      null,
                      "int32",
                      stringBucketParameters)));
      Schema stringSchema =
          new Schema(Collections.singletonList(Field.nullable("key", new ArrowType.Utf8())));
      try (VectorSchemaRoot root = VectorSchemaRoot.create(stringSchema, allocator)) {
        VarCharVector keyVector = (VarCharVector) root.getVector("key");
        keyVector.allocateNew();
        keyVector.setSafe(0, "a".getBytes(StandardCharsets.UTF_8));
        keyVector.setSafe(1, "b".getBytes(StandardCharsets.UTF_8));
        keyVector.setNull(2);
        root.setRowCount(3);
        try (ArrowReader reader = ShardingEvaluator.evaluate(allocator, root, stringBucketSpec)) {
          assertTrue(reader.loadNextBatch());
          IntVector buckets = (IntVector) reader.getVectorSchemaRoot().getVector("key_bucket");
          assertEquals(1, buckets.get(0));
          assertEquals(5, buckets.get(1));
          assertEquals(0, buckets.get(2));
          assertFalse(reader.loadNextBatch());
        }
      }
    }
  }

  @Test
  void testInitializeMemWalRejectsConflictingSharding(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {1}, "base")) {
      InitializeMemWalParams params =
          new InitializeMemWalParams().withUnsharded().withBucketSharding("id", 4);
      assertThrows(IllegalArgumentException.class, () -> dataset.initializeMemWal(params));
    }
  }

  private static class CountingReader extends ArrowReader {
    private final String[] names;
    private int batchesRead;
    private boolean closed;

    CountingReader(BufferAllocator allocator, String... names) {
      super(allocator);
      this.names = names;
    }

    @Override
    public boolean loadNextBatch() throws IOException {
      if (batchesRead == names.length) {
        return false;
      }
      String name = names[batchesRead];
      if (name == null) {
        throw new IOException("injected reader failure");
      }
      // Reuse the same vectors so retaining a borrowed batch would overwrite earlier rows.
      VectorSchemaRoot root = getVectorSchemaRoot();
      ((BigIntVector) root.getVector("id")).setSafe(0, ++batchesRead);
      ((VarCharVector) root.getVector("name")).setSafe(0, name.getBytes(StandardCharsets.UTF_8));
      root.setRowCount(1);
      return true;
    }

    @Override
    protected Schema readSchema() {
      return LOOKUP_SCHEMA;
    }

    @Override
    public long bytesRead() {
      return 0;
    }

    @Override
    protected void closeReadSource() {
      closed = true;
    }
  }

  @Test
  void testShardWriterPutAndLsmScanner(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    String shardId = UUID.randomUUID().toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {0}, "base")) {
      dataset.initializeMemWal(
          new InitializeMemWalParams()
              .withWriterConfigDefaults(new ShardWriterConfig().withMaxMemtableRows(1)));

      try (ShardWriter writer = dataset.memWalWriter(shardId);
          CountingReader reader = new CountingReader(allocator, "one", "two", "three")) {
        IllegalArgumentException error =
            assertThrows(IllegalArgumentException.class, () -> writer.put(reader));
        assertTrue(error.getMessage().contains("max_memtable_rows=1"));
        assertEquals(2, reader.batchesRead);
        assertTrue(reader.closed);
        assertEquals(0, writer.stats().putCount());
      }

      ShardWriterConfig config =
          new ShardWriterConfig()
              .withDurableWrite(true)
              .withMaxWalBufferSize(1)
              .withMaxWalFlushIntervalMs(10)
              .withMaxMemtableRows(100_000)
              .withMaxMemtableBatches(2);

      try (ShardWriter writer = dataset.memWalWriter(shardId, config)) {
        assertEquals(shardId, writer.shardId());

        try (CountingReader reader = new CountingReader(allocator, "writer_1", "writer_2")) {
          writer.put(reader);
          assertTrue(reader.closed);
        }

        Map<Long, String> byId = Collections.emptyMap();
        long deadline = System.currentTimeMillis() + 10_000;
        while (System.currentTimeMillis() < deadline) {
          try (LsmScanner scanner = writer.lsmScanner();
              ArrowReader reader = scanner.scanBatches()) {
            byId = readByName(reader);
          }
          if ("writer_1".equals(byId.get(1L)) && "writer_2".equals(byId.get(2L))) {
            break;
          }
          Thread.sleep(50);
        }
        assertEquals("writer_1", byId.get(1L), "writer.lsmScanner() must see written rows");
        assertEquals("writer_2", byId.get(2L), "writer.lsmScanner() must see written rows");

        WriteStats stats = writer.stats();
        assertEquals(1, stats.putCount());
        assertEquals(0, stats.memtableFlushFailures());

        MemTableStats memtableStats = writer.memtableStats();
        assertTrue(memtableStats.generation() >= 0);
      }
    }
  }

  @Test
  void testShardWriterRejectsInputBeforeSubmitting(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {1, 2}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      try (ShardWriter writer = dataset.memWalWriter(UUID.randomUUID().toString())) {
        String payload = "x".repeat(4096);
        try (CountingReader reader = new CountingReader(allocator, payload, "unread")) {
          assertThrows(IllegalArgumentException.class, () -> writer.put(reader, 0));
          assertThrows(IllegalArgumentException.class, () -> writer.delete(reader, -1));
          assertFalse(reader.closed);
          assertEquals(0, reader.batchesRead);

          IllegalArgumentException error =
              assertThrows(IllegalArgumentException.class, () -> writer.put(reader, 1024));
          assertTrue(error.getMessage().contains("max_bytes=1024"));
          assertEquals(1, reader.batchesRead);
          assertTrue(reader.closed);
        }

        // Each batch fits alone. Even non-key columns count toward the delete budget.
        try (CountingReader reader = new CountingReader(allocator, payload, payload, "unread")) {
          IllegalArgumentException error =
              assertThrows(IllegalArgumentException.class, () -> writer.delete(reader, 6144));
          assertTrue(error.getMessage().contains("max_bytes=6144"));
          assertEquals(2, reader.batchesRead);
          assertTrue(reader.closed);
        }

        try (CountingReader reader = new CountingReader(allocator, "first", null)) {
          RuntimeException error = assertThrows(RuntimeException.class, () -> writer.put(reader));
          assertTrue(error.getMessage().contains("injected reader failure"));
          assertTrue(reader.closed);
        }
        assertEquals(0, writer.stats().putCount());
        assertEquals(0, writer.memtableStats().rowCount());
      }
    }
  }

  /** {@code id} is an int64 primary key and {@code d} is the decimal column under test. */
  private static Schema decimalSchema(ArrowType.Decimal decimal) {
    return new Schema(
        Arrays.asList(
            new Field("id", new FieldType(false, new ArrowType.Int(64, true), null, PK_META), null),
            Field.nullable("d", decimal)));
  }

  /** Creates an empty 2.3 dataset whose {@code d} column is stored as Decimal32(9, 2). */
  private static Dataset createDecimal32Dataset(BufferAllocator allocator, String path) {
    Dataset dataset =
        Dataset.write()
            .allocator(allocator)
            .schema(decimalSchema(new ArrowType.Decimal(9, 2, 32)))
            .uri(path)
            .dataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_NEXT)
            .execute();
    assertEquals(new ArrowType.Decimal(9, 2, 32), dataset.getSchema().findField("d").getType());
    return dataset;
  }

  /** Arrow Java can only build Decimal128, so this is what Java callers send. */
  private static VectorSchemaRoot decimal128Root(
      BufferAllocator allocator, long[] ids, String... values) {
    VectorSchemaRoot root =
        VectorSchemaRoot.create(decimalSchema(new ArrowType.Decimal(18, 2, 128)), allocator);
    root.allocateNew();
    BigIntVector idVector = (BigIntVector) root.getVector("id");
    DecimalVector dVector = (DecimalVector) root.getVector("d");
    for (int i = 0; i < ids.length; i++) {
      idVector.setSafe(i, ids[i]);
      dVector.setSafe(i, new BigDecimal(values[i]));
    }
    root.setRowCount(ids.length);
    return root;
  }

  private static Map<Long, String> readDecimalsById(ArrowReader reader) throws Exception {
    Map<Long, String> byId = new HashMap<>();
    while (reader.loadNextBatch()) {
      VectorSchemaRoot root = reader.getVectorSchemaRoot();
      assertEquals(new ArrowType.Decimal(9, 2, 128), root.getSchema().findField("d").getType());
      BigIntVector idVector = (BigIntVector) root.getVector("id");
      DecimalVector dVector = (DecimalVector) root.getVector("d");
      for (int i = 0; i < root.getRowCount(); i++) {
        byId.put(idVector.get(i), dVector.getObject(i).toPlainString());
      }
    }
    return byId;
  }

  /** Polls the writer's LSM view until it equals {@code expected} or the deadline passes. */
  private static Map<Long, String> awaitDecimalRows(ShardWriter writer, Map<Long, String> expected)
      throws Exception {
    Map<Long, String> byId = Collections.emptyMap();
    long deadline = System.currentTimeMillis() + 10_000;
    while (System.currentTimeMillis() < deadline) {
      try (LsmScanner scanner = writer.lsmScanner();
          ArrowReader reader = scanner.scanBatches()) {
        byId = readDecimalsById(reader);
      }
      if (expected.equals(byId)) {
        break;
      }
      Thread.sleep(50);
    }
    return byId;
  }

  private static ShardWriterConfig durableConfig() {
    return new ShardWriterConfig()
        .withDurableWrite(true)
        .withMaxWalBufferSize(1)
        .withMaxWalFlushIntervalMs(10);
  }

  /**
   * Java cannot build a Decimal32 vector, so it sends Decimal128 and lance-jni narrows it to the
   * column type by name, as it does for dataset appends.
   */
  @Test
  void testShardWriterNarrowsDecimal128IntoDecimal32Column(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDecimal32Dataset(allocator, path)) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      try (ShardWriter writer =
          dataset.memWalWriter(UUID.randomUUID().toString(), durableConfig())) {
        try (VectorSchemaRoot root = decimal128Root(allocator, new long[] {1, 2}, "1.25", "-2.50");
            ArrowReader reader = toReader(allocator, root)) {
          writer.put(reader);
        }
        Map<Long, String> expected = Map.of(1L, "1.25", 2L, "-2.50");
        assertEquals(expected, awaitDecimalRows(writer, expected));
      }
    }
  }

  /** A value that does not fit the column's precision fails the put instead of becoming null. */
  @Test
  void testShardWriterRejectsDecimal128Overflow(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDecimal32Dataset(allocator, path)) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      try (ShardWriter writer = dataset.memWalWriter(UUID.randomUUID().toString());
          // Ten million at scale 2 needs 10 digits, one more than Decimal32(9, 2) holds.
          VectorSchemaRoot root =
              decimal128Root(allocator, new long[] {1, 2}, "1.25", "10000000.00");
          ArrowReader reader = toReader(allocator, root)) {
        IllegalArgumentException error =
            assertThrows(IllegalArgumentException.class, () -> writer.put(reader));
        assertTrue(
            error.getMessage().contains("Column 'd' cannot be narrowed"), error.getMessage());
        assertTrue(error.getMessage().contains("Decimal32(9, 2)"), error.getMessage());
        assertEquals(0, writer.stats().putCount());
      }
    }
  }

  /** Arrow rejects a null in a non-nullable column while reading it, which is invalid input. */
  @Test
  void testShardWriterReportsInvalidReaderBatchAsIllegalArgument(@TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("base").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {1}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      try (ShardWriter writer = dataset.memWalWriter(UUID.randomUUID().toString());
          VectorSchemaRoot root = lookupRoot(allocator, new long[] {2}, "writer")) {
        ((BigIntVector) root.getVector("id")).setNull(0);
        try (ArrowReader reader = toReader(allocator, root)) {
          IllegalArgumentException error =
              assertThrows(IllegalArgumentException.class, () -> writer.put(reader));
          assertTrue(error.getMessage().contains("non-nullable"), error.getMessage());
        }
        assertEquals(0, writer.stats().putCount());
      }
    }
  }

  /** Delete reads only the key, so a non-key Decimal128 value is not checked against the column. */
  @Test
  void testShardWriterDeleteIgnoresNonKeyDecimal128(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDecimal32Dataset(allocator, path)) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      try (ShardWriter writer =
          dataset.memWalWriter(UUID.randomUUID().toString(), durableConfig())) {
        try (VectorSchemaRoot root = decimal128Root(allocator, new long[] {1, 2}, "1.25", "2.50");
            ArrowReader reader = toReader(allocator, root)) {
          writer.put(reader);
        }
        try (VectorSchemaRoot keys = decimal128Root(allocator, new long[] {2}, "10000000.00");
            ArrowReader reader = toReader(allocator, keys)) {
          writer.delete(reader);
        }
        Map<Long, String> expected = Map.of(1L, "1.25");
        assertEquals(expected, awaitDecimalRows(writer, expected));
      }
    }
  }

  @Test
  void testShardWriterDeleteMasksBaseRow(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    String shardId = UUID.randomUUID().toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {1, 2, 3}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams());

      ShardWriterConfig config =
          new ShardWriterConfig()
              .withDurableWrite(true)
              .withMaxWalBufferSize(1)
              .withMaxWalFlushIntervalMs(10);

      try (ShardWriter writer = dataset.memWalWriter(shardId, config)) {
        try (VectorSchemaRoot root = lookupRoot(allocator, new long[] {4}, "writer");
            ArrowReader reader = toReader(allocator, root)) {
          writer.put(reader);
        }
        try (VectorSchemaRoot keys = keysRoot(allocator, new long[] {2});
            ArrowReader reader = toReader(allocator, keys)) {
          writer.delete(reader);
        }

        Map<Long, String> byId = Collections.emptyMap();
        long deadline = System.currentTimeMillis() + 10_000;
        while (System.currentTimeMillis() < deadline) {
          try (LsmScanner scanner = writer.lsmScanner();
              ArrowReader reader = scanner.scanBatches()) {
            byId = readByName(reader);
          }
          if (!byId.containsKey(2L) && "writer_4".equals(byId.get(4L))) {
            break;
          }
          Thread.sleep(50);
        }

        assertEquals("base_1", byId.get(1L));
        assertFalse(byId.containsKey(2L), "deleted base row should be masked by the tombstone");
        assertEquals("base_3", byId.get(3L));
        assertEquals("writer_4", byId.get(4L));
      }
    }
  }

  @Test
  void testShardWriterFlushPublishesToIndependentReader(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    String shardId = UUID.randomUUID().toString();
    ShardWriterConfig config =
        new ShardWriterConfig().withDurableWrite(true).withMaxWalBufferSize(1);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {0}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      try (ShardWriter writer = dataset.memWalWriter(shardId, config)) {
        putLookupRow(writer, allocator, 1);
        assertPublishedRows(allocator, path, shardId, 0, Map.of(0L, "base_0"));

        writer.flush();
        assertPublishedRows(allocator, path, shardId, 1, Map.of(0L, "base_0", 1L, "writer_1"));

        writer.flush();
        assertPublishedRows(allocator, path, shardId, 1, Map.of(0L, "base_0", 1L, "writer_1"));

        putLookupRow(writer, allocator, 2);
        writer.flush();
        assertPublishedRows(
            allocator, path, shardId, 2, Map.of(0L, "base_0", 1L, "writer_1", 2L, "writer_2"));

        writer.close();
        IllegalArgumentException closed =
            assertThrows(IllegalArgumentException.class, writer::flush);
        assertTrue(closed.getMessage().contains("ShardWriter is closed"));
      }
    }
  }

  @Test
  void testShardWriterFlushRejectsFencedWriter(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    String shardId = UUID.randomUUID().toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {0}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      try (ShardWriter writer = dataset.memWalWriter(shardId);
          ShardWriter successor = dataset.memWalWriter(shardId)) {
        RuntimeException fenced = assertThrows(RuntimeException.class, writer::flush);
        assertTrue(fenced.getMessage().contains("fenced"), fenced.getMessage());
        successor.flush();
      }
    }
  }

  @Test
  void testShardWriterCloseStopsConcurrentFlushRetries(@TempDir Path tempDir) throws Exception {
    assumeTrue(Files.getFileStore(tempDir).supportsFileAttributeView(PosixFileAttributeView.class));
    Path path = tempDir.resolve("base");
    String shardId = UUID.randomUUID().toString();
    ShardWriterConfig config =
        new ShardWriterConfig().withDurableWrite(true).withMaxWalBufferSize(1);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path.toString(), new long[] {0}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      String dirId = dataset.memWalIndexDetails().orElseThrow().dirId();
      Path shardDir = path.resolve("_" + dirId + "_mem_wal").resolve(shardId);
      try (ShardWriter writer = dataset.memWalWriter(shardId, config)) {
        putLookupRow(writer, allocator, 1);
        Set<PosixFilePermission> permissions = Files.getPosixFilePermissions(shardDir);
        ExecutorService executor = Executors.newFixedThreadPool(2);
        try {
          // Block new SSTable directories while leaving the existing WAL and manifest readable.
          Files.setPosixFilePermissions(shardDir, PosixFilePermissions.fromString("r-x------"));
          assumeFalse(Files.isWritable(shardDir));

          Future<?> flush =
              executor.submit(
                  () -> {
                    writer.flush();
                    return null;
                  });
          executor
              .submit(
                  () -> {
                    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
                    while (writer.stats().memtableFlushFailures() == 0) {
                      assertTrue(System.nanoTime() < deadline, "Expected an SSTable flush failure");
                      Thread.sleep(10);
                    }
                    putLookupRow(writer, allocator, 2);
                    return null;
                  })
              .get(5, TimeUnit.SECONDS);
          assertFalse(flush.isDone(), "Flush must wait while publication is retrying");

          Future<?> close = executor.submit(writer::close);
          for (Future<?> pending : List.of(flush, close)) {
            ExecutionException failure =
                assertThrows(ExecutionException.class, () -> pending.get(5, TimeUnit.SECONDS));
            RuntimeException cause = assertInstanceOf(RuntimeException.class, failure.getCause());
            assertTrue(cause.getMessage().contains("SSTable flush failed"), cause.getMessage());
          }
        } finally {
          Files.setPosixFilePermissions(shardDir, permissions);
          executor.shutdownNow();
        }
      }
    }
  }

  @Test
  void testLsmScannerFromSnapshots(@TempDir Path tempDir) throws Exception {
    String basePath = tempDir.resolve("base").toString();
    String shardId = UUID.randomUUID().toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, basePath, new long[] {1, 2, 3}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams());

      // SSTable overwrites id=2.
      String dirId = dataset.memWalIndexDetails().orElseThrow().dirId();
      String genPath = basePath + "/_" + dirId + "_mem_wal/" + shardId + "/gen_1";
      writeSsTable(allocator, genPath, new long[] {2}, "gen1");

      ShardSnapshot snapshot =
          new ShardSnapshot(shardId).withSsTable(1, "gen_1").withCurrentGeneration(2);

      try (LsmScanner scanner =
              LsmScanner.fromSnapshots(dataset, Collections.singletonList(snapshot));
          ArrowReader reader = scanner.scanBatches()) {
        Map<Long, String> byId = readByName(reader);
        assertEquals(3, byId.size(), "Expected 3 deduplicated rows");
        assertEquals("base_1", byId.get(1L));
        assertEquals("gen1_2", byId.get(2L), "SSTable must win over base");
        assertEquals("base_3", byId.get(3L));
      }

      try (LsmScanner scanner =
              LsmScanner.fromSnapshots(dataset, Collections.singletonList(snapshot))
                  .limit(Optional.empty(), Optional.of(1L));
          ArrowReader reader = scanner.scanBatches()) {
        Map<Long, String> byId = readByName(reader);
        assertEquals(2, byId.size(), "Offset-only LSM scan should not require a limit");
      }
    }
  }

  @Test
  void testPointLookupDictionarySchema(@TempDir Path tempDir) throws Exception {
    DictionaryEncoding encoding = new DictionaryEncoding(0, false, new ArrowType.Int(16, true));
    Field name = new Field("name", new FieldType(true, ArrowType.Utf8.INSTANCE, encoding), null);
    Schema schema = new Schema(List.of(LOOKUP_SCHEMA.findField("id"), name));
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            Dataset.write()
                .allocator(allocator)
                .uri(tempDir.resolve("base").toString())
                .schema(schema)
                .execute();
        BigIntVector key = new BigIntVector("id", allocator)) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      key.setSafe(0, 1L);
      key.setValueCount(1);
      try (LsmPointLookupPlanner planner = new LsmPointLookupPlanner(dataset, List.of());
          ExecutionPlan plan = planner.planLookup(key);
          StructVector badPk = StructVector.empty("pk", allocator);
          BigIntVector emptyPk = new BigIntVector("id", allocator)) {
        assertEquals(name, plan.datasetSchema().findField("name"));
        assertEquals(name, plan.schema().findField("name"));
        badPk.addOrGet("a", FieldType.nullable(new ArrowType.Int(32, true)), IntVector.class);
        badPk.addOrGet(
            "b", new FieldType(true, new ArrowType.Int(16, true), encoding), SmallIntVector.class);
        badPk.allocateNew();
        badPk.setValueCount(1);
        long base = allocator.getAllocatedMemory();
        assertThrows(NullPointerException.class, () -> planner.planLookup(badPk));
        assertThrows(IllegalArgumentException.class, () -> planner.planLookup(emptyPk));
        assertEquals(base, allocator.getAllocatedMemory());
      }
    }
  }

  @Test
  void testPointLookup(@TempDir Path tempDir) throws Exception {
    String basePath = tempDir.resolve("base").toString();
    String shardId = UUID.randomUUID().toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, basePath, new long[] {1, 2, 3}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams());

      String dirId = dataset.memWalIndexDetails().orElseThrow().dirId();
      String genPath = basePath + "/_" + dirId + "_mem_wal/" + shardId + "/gen_1";
      writeSsTable(allocator, genPath, new long[] {2}, "gen1");

      ShardSnapshot snapshot =
          new ShardSnapshot(shardId).withSsTable(1, "gen_1").withCurrentGeneration(2);

      try (LsmPointLookupPlanner planner =
          new LsmPointLookupPlanner(dataset, Collections.singletonList(snapshot))) {
        // id=2 must resolve to the SSTable value.
        assertEquals("gen1_2", lookup(planner, allocator, 2L));
        // id=1 only exists in the base table.
        assertEquals("base_1", lookup(planner, allocator, 1L));
        // id=99 does not exist.
        assertEquals(null, lookup(planner, allocator, 99L));
      }
    }
  }

  /** Run a single-key point lookup and return the resolved name, or {@code null} if absent. */
  private static String lookup(LsmPointLookupPlanner planner, BufferAllocator allocator, long id)
      throws Exception {
    try (BigIntVector pkVector = new BigIntVector("id", allocator)) {
      pkVector.allocateNew(1);
      pkVector.set(0, id);
      pkVector.setValueCount(1);
      try (ExecutionPlan plan = planner.planLookup(pkVector);
          ArrowReader reader = plan.toReader()) {
        Map<Long, String> byId = readByName(reader);
        return byId.get(id);
      }
    }
  }

  /**
   * Point lookup and vector search plans return a JSON column as Arrow JSON text, the same as a
   * dataset scan, not as Lance's stored JSONB bytes.
   */
  @Test
  void testPlansReturnJsonColumnsAsArrowJson(@TempDir Path tempDir) throws Exception {
    Field vec =
        new Field(
            "vec",
            FieldType.nullable(new ArrowType.FixedSizeList(2)),
            Collections.singletonList(
                new Field(
                    "item",
                    FieldType.nullable(new ArrowType.FloatingPoint(FloatingPointPrecision.SINGLE)),
                    null)));
    Schema schema =
        new Schema(
            Arrays.asList(LOOKUP_SCHEMA.findField("id"), JsonFields.jsonUtf8("doc", true), vec));
    String[] docs = {"{\"a\":1}", "{\"b\":2}"};
    try (BufferAllocator allocator = new RootAllocator()) {
      Dataset dataset;
      try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
        BigIntVector ids = (BigIntVector) root.getVector("id");
        VarCharVector docVector = (VarCharVector) root.getVector("doc");
        FixedSizeListVector vecVector = (FixedSizeListVector) root.getVector("vec");
        Float4Vector items = (Float4Vector) vecVector.getDataVector();
        ids.allocateNew(2);
        docVector.allocateNew();
        vecVector.allocateNew();
        for (int i = 0; i < 2; i++) {
          ids.set(i, i + 1);
          docVector.setSafe(i, docs[i].getBytes(StandardCharsets.UTF_8));
          vecVector.setNotNull(i);
          items.setSafe(2 * i, (float) i);
          items.setSafe(2 * i + 1, (float) i);
        }
        root.setRowCount(2);
        try (ArrowReader reader = toReader(allocator, root)) {
          dataset =
              Dataset.write()
                  .allocator(allocator)
                  .reader(reader)
                  .uri(tempDir.resolve("base").toString())
                  .execute();
        }
      }
      try {
        dataset.initializeMemWal(new InitializeMemWalParams());
        Field scanDoc;
        Map<Long, String> expected;
        try (LanceScanner scanner = dataset.newScan();
            ArrowReader reader = scanner.scanBatches()) {
          scanDoc = reader.getVectorSchemaRoot().getSchema().findField("doc");
          expected = readDocs(reader);
        }
        assertEquals(Map.of(1L, docs[0], 2L, docs[1]), expected);

        try (LsmPointLookupPlanner planner =
                new LsmPointLookupPlanner(dataset, Collections.emptyList());
            BigIntVector key = new BigIntVector("id", allocator)) {
          key.allocateNew(1);
          key.set(0, 1L);
          key.setValueCount(1);
          try (ExecutionPlan plan = planner.planLookup(key)) {
            assertEquals(scanDoc, plan.schema().findField("doc"));
            try (ArrowReader reader = plan.toReader()) {
              assertEquals(scanDoc, reader.getVectorSchemaRoot().getSchema().findField("doc"));
              assertEquals(Map.of(1L, docs[0]), readDocs(reader));
            }
          }
        }

        try (LsmVectorSearchPlanner planner =
                new LsmVectorSearchPlanner(dataset, Collections.emptyList(), "vec");
            Float4Vector query = new Float4Vector("q", allocator)) {
          query.allocateNew(2);
          query.set(0, 1.0f);
          query.set(1, 1.0f);
          query.setValueCount(2);
          try (ExecutionPlan plan = planner.planSearch(query, 2)) {
            assertEquals(scanDoc, plan.schema().findField("doc"));
            try (ArrowReader reader = plan.toReader()) {
              assertEquals(scanDoc, reader.getVectorSchemaRoot().getSchema().findField("doc"));
              assertEquals(expected, readDocs(reader));
            }
          }
        }
      } finally {
        dataset.close();
      }
    }
  }

  /** A plan result can be read inside an index progress callback, which runs on the runtime. */
  @Test
  void testReadPlanResultInIndexProgressCallback(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {1, 2}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      try (LsmPointLookupPlanner planner =
              new LsmPointLookupPlanner(dataset, Collections.emptyList());
          BigIntVector key = new BigIntVector("id", allocator)) {
        key.allocateNew(1);
        key.set(0, 1L);
        key.setValueCount(1);
        try (ExecutionPlan plan = planner.planLookup(key);
            ArrowReader reader = plan.toReader()) {
          AtomicBoolean started = new AtomicBoolean();
          List<Long> idsRead = Collections.synchronizedList(new ArrayList<>());
          IndexBuildProgress progress =
              new IndexBuildProgress() {
                @Override
                public void stageStart(String stage, Optional<Long> total, String unit) {
                  if (!started.compareAndSet(false, true)) {
                    return;
                  }
                  try {
                    while (reader.loadNextBatch()) {
                      VectorSchemaRoot root = reader.getVectorSchemaRoot();
                      BigIntVector ids = (BigIntVector) root.getVector("id");
                      for (int i = 0; i < root.getRowCount(); i++) {
                        idsRead.add(ids.get(i));
                      }
                    }
                  } catch (IOException e) {
                    throw new UncheckedIOException(e);
                  }
                }

                @Override
                public void stageProgress(String stage, long completed) {}

                @Override
                public void stageComplete(String stage) {}
              };
          IndexParams params =
              IndexParams.builder()
                  .setScalarIndexParams(ScalarIndexParams.create("btree", "{}"))
                  .build();
          dataset.createIndex(
              IndexOptions.builder(Collections.singletonList("id"), IndexType.BTREE, params)
                  .withIndexName("id_btree")
                  .build(),
              progress);
          assertEquals(Collections.singletonList(1L), idsRead);
        }
      }
    }
  }

  /** Read a stream into an {@code id -> doc} map, with each JSON value as text. */
  private static Map<Long, String> readDocs(ArrowReader reader) throws Exception {
    Map<Long, String> byId = new HashMap<>();
    while (reader.loadNextBatch()) {
      VectorSchemaRoot root = reader.getVectorSchemaRoot();
      BigIntVector idVector = (BigIntVector) root.getVector("id");
      FieldVector docVector = root.getVector("doc");
      for (int i = 0; i < root.getRowCount(); i++) {
        Object value = docVector.getObject(i);
        byId.put(
            idVector.get(i),
            value instanceof byte[] ? "<binary>" : value == null ? null : value.toString());
      }
    }
    return byId;
  }

  @Test
  void testMergeInsertMarkSstablesAsCompacted(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    String shardId = UUID.randomUUID().toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      Dataset dataset = writeLookupDataset(allocator, path, new long[] {1, 2, 3}, "base");
      try {
        dataset.initializeMemWal(new InitializeMemWalParams());
        String dirId = dataset.memWalIndexDetails().orElseThrow().dirId();
        assertFalse(dirId.isEmpty());

        // A dirId other than the table's MemWAL is refused.
        MergeInsertParams staleParams =
            new MergeInsertParams(Collections.singletonList("id"))
                .withMatchedUpdateAll()
                .markSstablesAsCompacted(
                    "stale", Collections.singletonList(new CompactedSsTable(shardId, 1)));
        try (VectorSchemaRoot root = lookupRoot(allocator, new long[] {2}, "stale");
            ArrowReader reader = toReader(allocator, root);
            ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
          Data.exportArrayStream(allocator, reader, stream);
          RuntimeException error =
              assertThrows(RuntimeException.class, () -> dataset.mergeInsert(staleParams, stream));
          assertTrue(error.getMessage().contains("Stale MemWAL"), error.getMessage());
        }

        MergeInsertParams params =
            new MergeInsertParams(Collections.singletonList("id"))
                .withMatchedUpdateAll()
                .withNotMatched(MergeInsertParams.WhenNotMatched.InsertAll)
                .markSstablesAsCompacted(
                    dirId, Collections.singletonList(new CompactedSsTable(shardId, 1)));

        try (VectorSchemaRoot root = lookupRoot(allocator, new long[] {2, 4}, "merged");
            ArrowReader reader = toReader(allocator, root);
            ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
          Data.exportArrayStream(allocator, reader, stream);
          MergeInsertResult result = dataset.mergeInsert(params, stream);
          Dataset merged = result.dataset();
          try {
            assertEquals(4, merged.countRows(), "merge insert should yield 4 rows");
          } finally {
            merged.close();
          }
        }
      } finally {
        dataset.close();
      }
    }
  }

  private static final int VDIM = 32;

  private static Schema vectorSchema() {
    Field idField =
        new Field("id", new FieldType(false, new ArrowType.Int(32, true), null, PK_META), null);
    Field vecField =
        new Field(
            "vec",
            FieldType.nullable(new ArrowType.FixedSizeList(VDIM)),
            Collections.singletonList(
                new Field(
                    "item",
                    FieldType.nullable(new ArrowType.FloatingPoint(FloatingPointPrecision.SINGLE)),
                    null)));
    return new Schema(Arrays.asList(idField, vecField));
  }

  @Test
  void testVectorSearch(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("vec").toString();
    int rows = 400;
    try (BufferAllocator allocator = new RootAllocator()) {
      Schema schema = vectorSchema();
      Dataset dataset;
      try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
        IntVector idVector = (IntVector) root.getVector("id");
        FixedSizeListVector vecVector = (FixedSizeListVector) root.getVector("vec");
        Float4Vector items = (Float4Vector) vecVector.getDataVector();
        idVector.allocateNew(rows);
        vecVector.allocateNew();
        for (int i = 0; i < rows; i++) {
          idVector.set(i, i);
          vecVector.setNotNull(i);
          for (int d = 0; d < VDIM; d++) {
            items.setSafe(i * VDIM + d, (float) (i * VDIM + d));
          }
        }
        root.setRowCount(rows);
        try (ArrowReader reader = toReader(allocator, root)) {
          dataset = Dataset.write().allocator(allocator).reader(reader).uri(path).execute();
        }
      }

      try {
        IndexParams params =
            IndexParams.builder()
                .setVectorIndexParams(VectorIndexParams.ivfPq(2, 8, 2, DistanceType.L2, 2))
                .build();
        dataset.createIndex(
            Collections.singletonList("vec"),
            IndexType.VECTOR,
            Optional.of("vec_idx"),
            params,
            true);
        dataset.initializeMemWal(
            new InitializeMemWalParams()
                .withMaintainedIndexes(Collections.singletonList("vec_idx")));

        try (LsmVectorSearchPlanner planner =
            new LsmVectorSearchPlanner(dataset, Collections.emptyList(), "vec")) {
          int[] queryIds = {10, 50, 100, 200, 300, 350};
          int found = 0;
          for (int queryId : queryIds) {
            try (Float4Vector query = new Float4Vector("q", allocator)) {
              query.allocateNew(VDIM);
              for (int d = 0; d < VDIM; d++) {
                query.set(d, (float) (queryId * VDIM + d));
              }
              query.setValueCount(VDIM);
              try (ExecutionPlan plan = planner.planSearch(query, 10);
                  ArrowReader reader = plan.toReader()) {
                while (reader.loadNextBatch()) {
                  VectorSchemaRoot result = reader.getVectorSchemaRoot();
                  IntVector ids = (IntVector) result.getVector("id");
                  for (int i = 0; i < result.getRowCount(); i++) {
                    if (ids.get(i) == queryId) {
                      found++;
                    }
                  }
                }
              }
            }
          }
          double recall = (double) found / queryIds.length;
          assertTrue(recall >= 0.5, "vector search recall too low: " + recall);
        }

        try (LsmVectorSearchPlanner planner =
                new LsmVectorSearchPlanner(
                    dataset, Collections.emptyList(), "vec", null, null, "id >= 200");
            Float4Vector query = new Float4Vector("q", allocator)) {
          int filteredQueryId = 250;
          query.allocateNew(VDIM);
          for (int d = 0; d < VDIM; d++) {
            query.set(d, (float) (filteredQueryId * VDIM + d));
          }
          query.setValueCount(VDIM);

          int filteredRows = 0;
          boolean foundFilteredNearest = false;
          try (ExecutionPlan plan =
                  planner.planSearch(query, 20, 2, Collections.singletonList("id"), false);
              ArrowReader reader = plan.toReader()) {
            while (reader.loadNextBatch()) {
              VectorSchemaRoot result = reader.getVectorSchemaRoot();
              IntVector ids = (IntVector) result.getVector("id");
              for (int i = 0; i < result.getRowCount(); i++) {
                int id = ids.get(i);
                assertTrue(id >= 200, "filtered vector search returned id " + id);
                if (id == filteredQueryId) {
                  foundFilteredNearest = true;
                }
                filteredRows++;
              }
            }
          }
          assertTrue(filteredRows > 0, "filtered vector search should return rows");
          assertTrue(
              foundFilteredNearest, "filtered vector search recall missed id " + filteredQueryId);
          try (Float4Vector wrongDim = new Float4Vector("q", allocator)) {
            wrongDim.allocateNew(1);
            wrongDim.setValueCount(1);
            long base = allocator.getAllocatedMemory();
            assertThrows(IllegalArgumentException.class, () -> planner.planSearch(wrongDim, 5));
            assertEquals(base, allocator.getAllocatedMemory());
          }
        }
      } finally {
        dataset.close();
      }
    }
  }

  @Test
  void testShardWriterPutAndDeleteWithForeignRoot(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    try (BufferAllocator setup = new RootAllocator();
        Dataset ds = writeLookupDataset(setup, path, new long[] {1, 2}, "base")) {
      ds.initializeMemWal(new InitializeMemWalParams());
    }

    try (Dataset dataset = Dataset.open().uri(path).build();
        ShardWriter writer = dataset.memWalWriter(UUID.randomUUID().toString(), durableConfig())) {
      try (BufferAllocator callerAlloc = new RootAllocator()) {
        try (VectorSchemaRoot putBatch = lookupRoot(callerAlloc, new long[] {3}, "writer");
            ArrowReader reader = toReader(callerAlloc, putBatch)) {
          writer.put(reader);
        }
        try (VectorSchemaRoot delBatch = keysRoot(callerAlloc, new long[] {2});
            ArrowReader reader = toReader(callerAlloc, delBatch)) {
          writer.delete(reader);
        }

        // Schema-init failure before export must still close the reader.
        CountingReader broken =
            new CountingReader(callerAlloc, "unused") {
              @Override
              protected Schema readSchema() {
                throw new IllegalStateException("schema failed");
              }
            };
        assertThrows(IllegalStateException.class, () -> writer.put(broken));
        assertTrue(broken.closed);
      }

      // The rows are readable after the caller's allocator is closed.
      writer.flush();
      try (LsmScanner scanner = writer.lsmScanner();
          ArrowReader reader = scanner.scanBatches()) {
        assertEquals(Map.of(1L, "base_1", 3L, "writer_3"), readByName(reader));
      }
    }
  }

  @Test
  void testShardingEvaluatorWithForeignRoot() throws Exception {
    ShardingField field =
        new ShardingField(
            "name",
            Collections.emptyList(),
            "identity",
            null,
            "utf8",
            Collections.singletonMap("column", "name"));
    ShardingSpec spec = new ShardingSpec(1, Collections.singletonList(field));
    try (BufferAllocator output = new RootAllocator()) {
      ArrowReader reader;
      try (BufferAllocator input = new RootAllocator();
          VectorSchemaRoot root = appendOnlyRoot(input, new long[] {1, 2}, "eval")) {
        reader = ShardingEvaluator.evaluate(output, root, spec);
      }
      // The result stays readable after the input and its allocator are closed.
      try (ArrowReader result = reader) {
        assertTrue(result.loadNextBatch());
        assertEquals(
            "eval_2", result.getVectorSchemaRoot().getVector("name").getObject(1).toString());
      }
    }
  }
}
