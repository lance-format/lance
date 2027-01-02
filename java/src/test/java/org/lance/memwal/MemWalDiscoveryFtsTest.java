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
import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexType;
import org.lance.index.scalar.InvertedIndexParams;
import org.lance.ipc.ColumnOrdering;
import org.lance.ipc.FullTextQuery;
import org.lance.merge.MergeInsertParams;
import org.lance.merge.MergeInsertResult;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.Float4Vector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.nio.channels.Channels;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Integration tests for MemWAL shard discovery and full-text search. */
public class MemWalDiscoveryFtsTest {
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

  private static VectorSchemaRoot lookupRoot(BufferAllocator allocator, long[] ids, String prefix) {
    String[] names = new String[ids.length];
    for (int i = 0; i < ids.length; i++) {
      names[i] = prefix + "_" + ids[i];
    }
    return textRoot(allocator, LOOKUP_SCHEMA, ids, names);
  }

  private static VectorSchemaRoot textRoot(
      BufferAllocator allocator, Schema schema, long[] ids, String[] names) {
    VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
    BigIntVector idVector = (BigIntVector) root.getVector("id");
    VarCharVector nameVector = (VarCharVector) root.getVector("name");
    idVector.allocateNew(ids.length);
    nameVector.allocateNew();
    for (int i = 0; i < ids.length; i++) {
      idVector.set(i, ids[i]);
      if (names[i] == null) {
        nameVector.setNull(i);
      } else {
        nameVector.setSafe(i, names[i].getBytes(StandardCharsets.UTF_8));
      }
    }
    root.setRowCount(ids.length);
    return root;
  }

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

  private static Dataset writeDataset(
      BufferAllocator allocator,
      Schema schema,
      String path,
      long[] ids,
      String[] names,
      Integer maxRowsPerFile)
      throws Exception {
    try (VectorSchemaRoot root = textRoot(allocator, schema, ids, names);
        ArrowReader reader = toReader(allocator, root)) {
      var builder = Dataset.write().allocator(allocator).reader(reader).uri(path);
      if (maxRowsPerFile != null) {
        builder.maxRowsPerFile(maxRowsPerFile);
      }
      return builder.execute();
    }
  }

  private static Dataset writeLookupDataset(
      BufferAllocator allocator, String path, long[] ids, String prefix) throws Exception {
    String[] names = new String[ids.length];
    for (int i = 0; i < ids.length; i++) {
      names[i] = prefix + "_" + ids[i];
    }
    return writeDataset(allocator, LOOKUP_SCHEMA, path, ids, names, null);
  }

  private static Map<Long, String> readRowsChecked(LsmScanner scanner, int expectedRows)
      throws Exception {
    int rowCount = 0;
    Map<Long, String> byId = new HashMap<>();
    try (ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        BigIntVector idVector = (BigIntVector) root.getVector("id");
        VarCharVector nameVector = (VarCharVector) root.getVector("name");
        for (int i = 0; i < root.getRowCount(); i++) {
          String name =
              nameVector.isNull(i) ? null : new String(nameVector.get(i), StandardCharsets.UTF_8);
          byId.put(idVector.get(i), name);
          rowCount++;
        }
      }
    }
    assertEquals(expectedRows, rowCount, "Unexpected row count including any duplicates");
    return byId;
  }

  private static List<Long> readIds(LsmScanner scanner) throws Exception {
    List<Long> ids = new ArrayList<>();
    try (ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        BigIntVector column = (BigIntVector) reader.getVectorSchemaRoot().getVector("id");
        for (int i = 0; i < column.getValueCount(); i++) {
          ids.add(column.get(i));
        }
      }
    }
    return ids;
  }

  private static Set<Long> readFtsIdsAndCheckScores(ArrowReader reader) throws Exception {
    Set<Long> ids = new HashSet<>();
    float prevScore = Float.POSITIVE_INFINITY;
    int rowCount = 0;
    while (reader.loadNextBatch()) {
      VectorSchemaRoot root = reader.getVectorSchemaRoot();
      BigIntVector idVector = (BigIntVector) root.getVector("id");
      Float4Vector scoreVector = (Float4Vector) root.getVector("_score");
      assertNotNull(scoreVector, "FTS results must include _score");
      for (int i = 0; i < root.getRowCount(); i++) {
        assertFalse(scoreVector.isNull(i), "_score must not be null");
        float score = scoreVector.get(i);
        assertTrue(Float.isFinite(score), "_score must be finite, got " + score);
        assertTrue(
            score <= prevScore, "_score must be nonincreasing: " + score + " > " + prevScore);
        prevScore = score;
        ids.add(idVector.get(i));
        rowCount++;
      }
    }
    assertEquals(ids.size(), rowCount, "FTS results must not duplicate primary keys");
    return ids;
  }

  private static ShardWriterConfig durableWriterConfig() {
    return new ShardWriterConfig()
        .withDurableWrite(true)
        .withMaxWalBufferSize(1)
        .withMaxWalFlushIntervalMs(10);
  }

  private static void putLookup(
      ShardWriter writer, BufferAllocator allocator, long[] ids, String prefix) throws Exception {
    try (VectorSchemaRoot root = lookupRoot(allocator, ids, prefix);
        ArrowReader reader = toReader(allocator, root)) {
      writer.put(reader);
    }
  }

  private static void putText(
      ShardWriter writer, BufferAllocator allocator, long[] ids, String[] names) throws Exception {
    try (VectorSchemaRoot root = textRoot(allocator, LOOKUP_SCHEMA, ids, names);
        ArrowReader reader = toReader(allocator, root)) {
      writer.put(reader);
    }
  }

  private static void deleteKeys(ShardWriter writer, BufferAllocator allocator, long[] ids)
      throws Exception {
    try (VectorSchemaRoot keys = keysRoot(allocator, ids);
        ArrowReader reader = toReader(allocator, keys)) {
      writer.delete(reader);
    }
  }

  private static String[] sortedShardIds() {
    String a = UUID.randomUUID().toString();
    String b = UUID.randomUUID().toString();
    return a.compareTo(b) < 0 ? new String[] {a, b} : new String[] {b, a};
  }

  private static List<Long> sstableGenerations(ShardSnapshot snapshot) {
    List<Long> gens = new ArrayList<>();
    for (SsTable sst : snapshot.sstables()) {
      assertFalse(sst.path().isEmpty(), "SSTable path must not be empty");
      gens.add(sst.generation());
    }
    return gens;
  }

  private static void createSimpleInvertedIndex(Dataset dataset, String column, String name) {
    IndexParams params =
        IndexParams.builder()
            .setScalarIndexParams(
                InvertedIndexParams.builder()
                    .baseTokenizer("simple")
                    .stem(false)
                    .removeStopWords(false)
                    .withPosition(true)
                    .build())
            .build();
    dataset.createIndex(
        IndexOptions.builder(Collections.singletonList(column), IndexType.INVERTED, params)
            .withIndexName(name)
            .build());
  }

  @Test
  void testLatestDiscoversFlushedShards(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    String[] shards = sortedShardIds();
    String shardA = shards[0];
    String shardB = shards[1];
    try (BufferAllocator allocator = new RootAllocator()) {
      Dataset dataset =
          writeDataset(
              allocator,
              LOOKUP_SCHEMA,
              path,
              new long[] {1, 2, 3},
              new String[] {"base_1", "base_2", "base_3"},
              2);
      try {
        assertEquals(2, dataset.getFragments().size());
        assertTrue(ShardSnapshot.discover(dataset).isEmpty());
        try (LsmScanner scanner = LsmScanner.latest(dataset)) {
          assertEquals(3, readRowsChecked(scanner, 3).size());
        }
        dataset.initializeMemWal(new InitializeMemWalParams());
        try (ShardWriter writerB = dataset.memWalWriter(shardB, durableWriterConfig())) {
          putLookup(writerB, allocator, new long[] {6}, "b1");
        }
        try (ShardWriter writerA = dataset.memWalWriter(shardA, durableWriterConfig())) {
          putLookup(writerA, allocator, new long[] {2, 4}, "a1");
          writerA.flush();
          putLookup(writerA, allocator, new long[] {4, 5}, "a2");
          writerA.flush();
        }
      } finally {
        dataset.close();
      }

      try (Dataset reader = Dataset.open().allocator(allocator).uri(path).build()) {
        assertEquals(3, reader.countRows());
        List<ShardSnapshot> discovered = ShardSnapshot.discover(reader);
        assertEquals(2, discovered.size());
        assertEquals(shardA, discovered.get(0).shardId());
        assertEquals(shardB, discovered.get(1).shardId());
        assertEquals(0, discovered.get(0).specId());
        assertEquals(3L, discovered.get(0).currentGeneration());
        assertEquals(List.of(1L, 2L), sstableGenerations(discovered.get(0)));
        assertEquals(List.of(1L), sstableGenerations(discovered.get(1)));

        Map<Long, String> expected =
            Map.of(1L, "base_1", 2L, "a1_2", 3L, "base_3", 4L, "a2_4", 5L, "a2_5", 6L, "b1_6");
        try (LsmScanner latest = LsmScanner.latest(reader)) {
          assertEquals(expected, readRowsChecked(latest, 6));
        }
        try (LsmScanner manual = LsmScanner.fromSnapshots(reader, discovered)) {
          assertEquals(expected, readRowsChecked(manual, 6));
        }
      }
    }
  }

  @Test
  void testDiscoverySkipsCompactedGenerations(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    String[] shards = sortedShardIds();
    String shardA = shards[0];
    String shardB = shards[1];
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {1, 2, 3}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      String dirId = dataset.memWalIndexDetails().orElseThrow().dirId();
      try (ShardWriter writerB = dataset.memWalWriter(shardB, durableWriterConfig())) {
        putLookup(writerB, allocator, new long[] {6}, "b1");
      }
      try (ShardWriter writerA = dataset.memWalWriter(shardA, durableWriterConfig())) {
        putLookup(writerA, allocator, new long[] {2, 4}, "a1");
        writerA.flush();
        putLookup(writerA, allocator, new long[] {4, 5}, "a2");
        writerA.flush();
      }

      MergeInsertParams params =
          new MergeInsertParams(Collections.singletonList("id"))
              .withMatchedUpdateAll()
              .withNotMatched(MergeInsertParams.WhenNotMatched.InsertAll)
              .markSstablesAsCompacted(
                  dirId, Collections.singletonList(new CompactedSsTable(shardA, 1)));
      try (VectorSchemaRoot root = lookupRoot(allocator, new long[] {2, 4}, "a1");
          ArrowReader reader = toReader(allocator, root);
          ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
        Data.exportArrayStream(allocator, reader, stream);
        MergeInsertResult result = dataset.mergeInsert(params, stream);
        try (Dataset merged = result.dataset()) {
          List<ShardSnapshot> discovered = ShardSnapshot.discover(merged);
          assertEquals(2, discovered.size());
          assertEquals(List.of(2L), sstableGenerations(discovered.get(0)));
          assertEquals(List.of(1L), sstableGenerations(discovered.get(1)));
          Map<Long, String> expected =
              Map.of(1L, "base_1", 2L, "a1_2", 3L, "base_3", 4L, "a2_4", 5L, "a2_5", 6L, "b1_6");
          try (LsmScanner latest = LsmScanner.latest(merged)) {
            assertEquals(expected, readRowsChecked(latest, 6));
          }
          try (LsmScanner manual = LsmScanner.fromSnapshots(merged, discovered)) {
            assertEquals(expected, readRowsChecked(manual, 6));
          }
        }
      }
    }
  }

  @Test
  void testWriterScannerReadsRowsCompactedAfterOpen(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    String[] shards = sortedShardIds();
    String shardB = shards[1];
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = writeLookupDataset(allocator, path, new long[] {1, 2}, "base")) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      String dirId = dataset.memWalIndexDetails().orElseThrow().dirId();
      try (ShardWriter writer = dataset.memWalWriter(shards[0], durableWriterConfig())) {
        putLookup(writer, allocator, new long[] {4}, "a");
        try (ShardWriter other = dataset.memWalWriter(shardB, durableWriterConfig())) {
          putLookup(other, allocator, new long[] {2, 3}, "b");
        }

        MergeInsertParams params =
            new MergeInsertParams(Collections.singletonList("id"))
                .withMatchedUpdateAll()
                .withNotMatched(MergeInsertParams.WhenNotMatched.InsertAll)
                .markSstablesAsCompacted(
                    dirId, Collections.singletonList(new CompactedSsTable(shardB, 1)));
        try (VectorSchemaRoot root = lookupRoot(allocator, new long[] {2, 3}, "b");
            ArrowReader reader = toReader(allocator, root);
            ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
          Data.exportArrayStream(allocator, reader, stream);
          MergeInsertResult result = dataset.mergeInsert(params, stream);
          try (Dataset merged = result.dataset();
              LsmScanner scanner = writer.lsmScanner(ShardSnapshot.discover(merged))) {
            assertEquals(
                Map.of(1L, "base_1", 2L, "b_2", 3L, "b_3", 4L, "a_4"), readRowsChecked(scanner, 4));
          }
        }
      }
    }
  }

  @Test
  void testFullTextSearchAcrossFlush(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("fts").toString();
    String shardId = UUID.randomUUID().toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            writeDataset(
                allocator,
                LOOKUP_SCHEMA,
                path,
                new long[] {1, 2, 3},
                new String[] {"ocean", "ocean current", null},
                null)) {
      createSimpleInvertedIndex(dataset, "name", "name_idx");
      dataset.initializeMemWal(
          new InitializeMemWalParams()
              .withMaintainedIndexes(Collections.singletonList("name_idx"))
              .withUnsharded());

      try (ShardWriter writer = dataset.memWalWriter(shardId, durableWriterConfig());
          Dataset reader = Dataset.open().allocator(allocator).uri(path).build()) {
        putText(writer, allocator, new long[] {2, 4}, new String[] {"forest", "ocean tide"});

        FullTextQuery ocean = FullTextQuery.match("ocean", "name");
        try (LsmScanner scanner = writer.lsmScanner()) {
          assertSame(scanner, scanner.fullTextSearch(ocean));
          try (ArrowReader hits = scanner.scanBatches()) {
            assertEquals(Set.of(1L, 4L), readFtsIdsAndCheckScores(hits));
          }
        }
        try (LsmScanner latest = LsmScanner.latest(reader);
            ArrowReader hits = latest.fullTextSearch(ocean).scanBatches()) {
          assertEquals(Set.of(1L, 2L), readFtsIdsAndCheckScores(hits));
        }

        writer.flush();
        try (LsmScanner latest = LsmScanner.latest(reader);
            ArrowReader hits = latest.fullTextSearch(ocean).scanBatches()) {
          assertEquals(Set.of(1L, 4L), readFtsIdsAndCheckScores(hits));
        }

        deleteKeys(writer, allocator, new long[] {1});
        putText(writer, allocator, new long[] {5}, new String[] {"ocean"});
        try (LsmScanner ws = writer.lsmScanner();
            ArrowReader hits = ws.fullTextSearch(ocean).scanBatches()) {
          assertEquals(Set.of(4L, 5L), readFtsIdsAndCheckScores(hits));
        }

        writer.flush();
        Schema expectedSchema;
        try (LsmScanner latest = LsmScanner.latest(reader);
            ArrowReader hits = latest.fullTextSearch(ocean).scanBatches()) {
          assertEquals(Set.of(4L, 5L), readFtsIdsAndCheckScores(hits));
          expectedSchema = hits.getVectorSchemaRoot().getSchema();
        }
        try (LsmScanner latest = LsmScanner.latest(reader);
            ArrowReader hits =
                latest
                    .fullTextSearch(ocean)
                    .project(Collections.singletonList("id"))
                    .scanBatches()) {
          assertEquals(Set.of(4L, 5L), readFtsIdsAndCheckScores(hits));
        }
        try (LsmScanner latest = LsmScanner.latest(reader);
            ArrowReader hits =
                latest.fullTextSearch(ocean).filter("id = 5").limit(1).scanBatches()) {
          assertEquals(Set.of(5L), readFtsIdsAndCheckScores(hits));
        }
        try (LsmScanner latest = LsmScanner.latest(reader);
            ArrowReader hits = latest.fullTextSearch(ocean).limit(0).scanBatches()) {
          assertEquals(expectedSchema, hits.getVectorSchemaRoot().getSchema());
          assertTrue(readFtsIdsAndCheckScores(hits).isEmpty());
        }
      }
    }
  }

  @Test
  void testOrderByAcrossFlush(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("base").toString();
    ColumnOrdering.Builder name = new ColumnOrdering.Builder();
    name.setColumnName("name");
    ColumnOrdering.Builder id = new ColumnOrdering.Builder();
    id.setColumnName("id");
    List<ColumnOrdering> defaults = List.of(name.build(), id.build());
    name.setAscending(false);
    name.setNullFirst(false);
    List<ColumnOrdering> ranked = List.of(name.build(), id.build());

    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            writeDataset(
                allocator,
                LOOKUP_SCHEMA,
                path,
                new long[] {3, 1, 5, 2, 4, 6},
                new String[] {"x", "z", "m", "y", "m", null},
                2)) {
      dataset.initializeMemWal(new InitializeMemWalParams());
      try (ShardWriter writer =
          dataset.memWalWriter(UUID.randomUUID().toString(), durableWriterConfig())) {
        putText(writer, allocator, new long[] {1, 3, 7}, new String[] {"n", "w", "m"});
        deleteKeys(writer, allocator, new long[] {2});
        writer.flush();
        putText(writer, allocator, new long[] {1, 8}, new String[] {"a", null});
        deleteKeys(writer, allocator, new long[] {3});

        // Published order: 3(w), 1(n), 4/5/7(m), 6(NULL).
        try (Dataset reader = Dataset.open().allocator(allocator).uri(path).build();
            LsmScanner scanner = LsmScanner.latest(reader)) {
          assertEquals(List.of(1L, 4L), readIds(scanner.orderBy(ranked).limit(2, Optional.of(1L))));
        }
        // Writer order: 4/5/7(m), 1(a), 6/8(NULL).
        try (LsmScanner scanner = writer.lsmScanner()) {
          assertSame(scanner, scanner.orderBy(ranked));
          assertEquals(List.of(5L, 7L), readIds(scanner.limit(2, Optional.of(1L))));
          scanner.filter("id IN (8, 7, 6, 5, 4, 3, 2, 1, 1)");
          assertEquals(List.of(4L, 5L, 7L), readIds(scanner.limit(3)));
          assertEquals(List.of(5L, 7L), readIds(scanner.limit(2, Optional.of(1L))));
          assertEquals(
              List.of(6L, 8L, 1L, 4L, 5L, 7L),
              readIds(scanner.orderBy(defaults).limit(Optional.empty(), Optional.empty())));
        }
      }
    }
  }

  @Test
  void testOrderByValidation(@TempDir Path tempDir) throws Exception {
    ColumnOrdering.Builder key = new ColumnOrdering.Builder();
    key.setColumnName("name");
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            writeLookupDataset(allocator, tempDir.toString(), new long[] {1}, "base");
        LsmScanner scanner = LsmScanner.fromSnapshots(dataset, List.of())) {
      assertThrows(NullPointerException.class, () -> scanner.orderBy(null));
      assertThrows(
          NullPointerException.class, () -> scanner.orderBy(Collections.singletonList(null)));
      scanner.orderBy(List.of(key.build())).project(List.of("id"));
      assertEquals(1L, scanner.countRows());
      IllegalArgumentException missingProjection =
          assertThrows(IllegalArgumentException.class, scanner::scanBatches);
      assertTrue(missingProjection.getMessage().contains("not in the scan projection"));
      assertEquals(List.of(1L), readIds(scanner.orderBy(List.of())));
      key.setColumnName("missing");
      IllegalArgumentException missingColumn =
          assertThrows(IllegalArgumentException.class, () -> scanner.orderBy(List.of(key.build())));
      assertTrue(missingColumn.getMessage().contains("order_by column 'missing' not found"));
    }
  }

  @Test
  void testFullTextSearchErrors(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("fts_err").toString();
    String shardId = UUID.randomUUID().toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            writeDataset(
                allocator, LOOKUP_SCHEMA, path, new long[] {1}, new String[] {"ocean"}, null)) {
      createSimpleInvertedIndex(dataset, "name", "name_idx");
      dataset.initializeMemWal(
          new InitializeMemWalParams()
              .withMaintainedIndexes(Collections.singletonList("name_idx"))
              .withUnsharded());

      try (ShardWriter writer = dataset.memWalWriter(shardId, durableWriterConfig())) {
        putText(writer, allocator, new long[] {2}, new String[] {"ocean"});
        try (LsmScanner scanner = writer.lsmScanner()) {
          assertThrows(NullPointerException.class, () -> scanner.fullTextSearch(null));
          FullTextQuery dup = FullTextQuery.combinedFields("ocean", Arrays.asList("name", "name"));
          IllegalArgumentException dupError =
              assertThrows(IllegalArgumentException.class, () -> scanner.fullTextSearch(dup));
          assertTrue(dupError.getMessage().contains("unique"), dupError.getMessage());
          scanner.fullTextSearch(FullTextQuery.match("ocean", "name"));
          ColumnOrdering.Builder key = new ColumnOrdering.Builder();
          key.setColumnName("id");
          scanner.orderBy(List.of(key.build()));
          IllegalArgumentException conflict =
              assertThrows(IllegalArgumentException.class, scanner::scanBatches);
          assertTrue(conflict.getMessage().contains("order_by with vector or full-text search"));
          try (ArrowReader hits = scanner.orderBy(List.of()).scanBatches()) {
            assertEquals(Set.of(1L, 2L), readFtsIdsAndCheckScores(hits));
          }
        }
        try (LsmScanner scanner = writer.lsmScanner()) {
          scanner.fullTextSearch(FullTextQuery.match("ocean", "missing"));
          RuntimeException err = assertThrows(RuntimeException.class, scanner::scanBatches);
          assertTrue(err.getMessage().contains("missing"), err.getMessage());
        }
        try (LsmScanner scanner = writer.lsmScanner()) {
          FullTextQuery combined =
              FullTextQuery.combinedFields("ocean", Collections.singletonList("name"));
          scanner.fullTextSearch(combined);
          UnsupportedOperationException err =
              assertThrows(UnsupportedOperationException.class, scanner::scanBatches);
          assertTrue(err.getMessage().contains("combined_fields"), err.getMessage());
        }
      }
    }
  }

  @Test
  void testMemWalHandleChecks(@TempDir Path tempDir) throws Exception {
    String appendPath = tempDir.resolve("append_only").toString();
    String pkPath = tempDir.resolve("pk").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      assertThrows(NullPointerException.class, () -> ShardSnapshot.discover(null));
      assertThrows(NullPointerException.class, () -> LsmScanner.latest(null));

      try (Dataset appendOnly =
          writeDataset(
              allocator,
              APPEND_ONLY_SCHEMA,
              appendPath,
              new long[] {1},
              new String[] {"b"},
              null)) {
        assertTrue(ShardSnapshot.discover(appendOnly).isEmpty());
        IllegalArgumentException err =
            assertThrows(IllegalArgumentException.class, () -> LsmScanner.latest(appendOnly));
        assertTrue(err.getMessage().toLowerCase().contains("primary key"), err.getMessage());
      }

      Dataset closed = writeLookupDataset(allocator, pkPath, new long[] {1}, "base");
      closed.initializeMemWal(new InitializeMemWalParams());
      LsmScanner closedScanner = LsmScanner.latest(closed);
      closedScanner.close();
      assertThrows(IllegalArgumentException.class, () -> closedScanner.orderBy(List.of()));
      assertThrows(
          IllegalArgumentException.class,
          () -> closedScanner.fullTextSearch(FullTextQuery.match("base", "name")));

      closed.close();
      assertThrows(IllegalArgumentException.class, () -> ShardSnapshot.discover(closed));
      assertThrows(IllegalArgumentException.class, () -> LsmScanner.latest(closed));
    }
  }
}
