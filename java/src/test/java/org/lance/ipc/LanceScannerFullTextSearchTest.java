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
package org.lance.ipc;

import org.lance.Dataset;
import org.lance.DocumentGranularity;
import org.lance.WriteParams;
import org.lance.index.Index;
import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexType;
import org.lance.index.scalar.InvertedIndexParams;
import org.lance.index.scalar.NGramIndexParams;
import org.lance.index.scalar.ScalarIndexParams;

import com.google.protobuf.CodedInputStream;
import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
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
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LanceScannerFullTextSearchTest {

  @Test
  void testNamedFtsOptionsCopyAndReset() {
    FullTextQuery query = FullTextQuery.match("hello", "doc");
    FtsQueryOptions options = FtsQueryOptions.builder().indexName("raw_idx").build();
    ScanOptions named = new ScanOptions.Builder().fullTextQuery(query, options).build();
    ScanOptions.Builder copy = new ScanOptions.Builder(named);
    assertEquals(Optional.of("raw_idx"), copy.build().getFullTextIndexName());
    assertEquals(Optional.of(query), copy.build().getFullTextQuery());
    assertTrue(copy.fullTextQuery(query).build().getFullTextIndexName().isEmpty());
    assertTrue(
        FtsQueryOptions.builder()
            .indexName("raw_idx")
            .indexName(null)
            .build()
            .getIndexName()
            .isEmpty());
    assertThrows(NullPointerException.class, () -> copy.fullTextQuery(query, null));
  }

  @ParameterizedTest
  @ValueSource(strings = {"full", "partial", "empty"})
  void testNamedFtsSelection(String coverage) throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createNamedFtsDataset(allocator, coverage)) {
      FullTextQuery query =
          FullTextQuery.match(
              "hello", "doc", 1.0f, Optional.of(0), 50, FullTextQuery.Operator.OR, 0);
      ScanOptions unnamed = new ScanOptions.Builder().fullTextQuery(query).build();
      try (LanceScanner scanner = dataset.newScan(unnamed);
          ArrowReader reader = scanner.scanBatches()) {
        assertEquals(Arrays.asList(0, 2, 3), readIds(reader));
      }

      FtsQueryOptions options = FtsQueryOptions.builder().indexName("raw_idx").build();
      ScanOptions named = new ScanOptions.Builder().fullTextQuery(query, options).build();
      try (LanceScanner scanner = dataset.newScan(named);
          ArrowReader reader = scanner.scanBatches()) {
        assertEquals(Collections.singletonList(2), readIds(reader));
      }
      try (AsyncScanner scanner = AsyncScanner.create(dataset, named, allocator);
          ArrowReader reader = scanner.scanBatchesAsync().get(10, TimeUnit.SECONDS)) {
        assertEquals(Collections.singletonList(2), readIds(reader));
      }

      byte[] statistics = dataset.getFtsGlobalStatistics(query, options).toBytes();
      assertEquals("raw_idx", statisticsIndexName(statistics));
      assertArrayEquals(statistics, dataset.getFtsGlobalStatistics(query, options).toBytes());
      assertArrayEquals(statistics, FtsGlobalStatistics.fromBytes(statistics).toBytes());
      assertEquals(
          "simple_idx", statisticsIndexName(dataset.getFtsGlobalStatistics(query).toBytes()));
    }
  }

  @ParameterizedTest
  @MethodSource("invalidNamedQueries")
  void testInvalidNamedFtsSelection(FullTextQuery query, String indexName) throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createNamedFtsDataset(allocator, "full")) {
      if (indexName.equals("ngram_idx")) {
        dataset.createIndex(
            IndexOptions.builder(
                    Collections.singletonList("doc"),
                    IndexType.NGRAM,
                    IndexParams.builder()
                        .setScalarIndexParams(NGramIndexParams.builder().build())
                        .build())
                .withIndexName(indexName)
                .build());
      }
      FtsQueryOptions options = FtsQueryOptions.builder().indexName(indexName).build();
      RuntimeException error =
          assertThrows(
              RuntimeException.class,
              () -> {
                try (LanceScanner scanner =
                        dataset.newScan(
                            new ScanOptions.Builder().fullTextQuery(query, options).build());
                    ArrowReader reader = scanner.scanBatches()) {
                  reader.loadNextBatch();
                }
              });
      assertTrue(
          error.getMessage().contains(indexName.isEmpty() ? "index_name" : indexName),
          error.getMessage());
      if (query != null) {
        RuntimeException statisticsError =
            assertThrows(
                RuntimeException.class, () -> dataset.getFtsGlobalStatistics(query, options));
        assertTrue(
            statisticsError.getMessage().contains(indexName.isEmpty() ? "index_name" : indexName),
            statisticsError.getMessage());
      }
    }
  }

  static Stream<Arguments> invalidNamedQueries() {
    return Stream.of(
        Arguments.of(FullTextQuery.match("hello", "doc"), "missing_idx"),
        Arguments.of(FullTextQuery.match("hello", "doc"), "ngram_idx"),
        Arguments.of(FullTextQuery.match("hello", "doc"), ""),
        Arguments.of(FullTextQuery.match("hello", "title"), "raw_idx"),
        Arguments.of(
            FullTextQuery.match("hello", "doc", DocumentGranularity.LIST_ELEMENT), "raw_idx"),
        Arguments.of(FullTextQuery.multiMatch("hello", Arrays.asList("doc", "title")), "raw_idx"),
        Arguments.of(null, "raw_idx"));
  }

  private static Dataset createNamedFtsDataset(BufferAllocator allocator, String coverage)
      throws Exception {
    Schema schema =
        new Schema(
            Arrays.asList(
                Field.nullable("id", new ArrowType.Int(32, true)),
                Field.nullable("doc", ArrowType.Utf8.INSTANCE),
                Field.nullable("title", ArrowType.Utf8.INSTANCE)));
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      IntVector ids = (IntVector) root.getVector("id");
      VarCharVector docs = (VarCharVector) root.getVector("doc");
      VarCharVector titles = (VarCharVector) root.getVector("title");
      List<String> documents = Arrays.asList("hello world", null, "hello", "hello world");
      for (int i = 0; i < documents.size(); i++) {
        ids.setSafe(i, i);
        if (documents.get(i) == null) {
          docs.setNull(i);
        } else {
          docs.setSafe(i, documents.get(i).getBytes(StandardCharsets.UTF_8));
        }
        titles.setSafe(i, "hello".getBytes(StandardCharsets.UTF_8));
      }
      root.setRowCount(documents.size());
      try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
        writer.start();
        writer.writeBatch();
        writer.end();
      }
    }
    Dataset dataset;
    try (ArrowStreamReader reader =
        new ArrowStreamReader(new ByteArrayInputStream(out.toByteArray()), allocator)) {
      dataset =
          Dataset.write()
              .allocator(allocator)
              .reader(reader)
              .uri("memory://")
              .maxRowsPerFile(2)
              .execute();
    }
    try {
      assertEquals(2, dataset.getFragments().size());
      for (String tokenizer : Arrays.asList("simple", "raw")) {
        IndexParams params =
            IndexParams.builder()
                .setScalarIndexParams(
                    InvertedIndexParams.builder()
                        .baseTokenizer(tokenizer)
                        .stem(false)
                        .removeStopWords(false)
                        .withPosition(true)
                        .build())
                .build();
        String name = tokenizer + "_idx";
        if (coverage.equals("segments") && tokenizer.equals("simple")) {
          List<Index> segments = new ArrayList<>();
          for (var fragment : dataset.getFragments()) {
            segments.add(
                dataset.createIndex(
                    IndexOptions.builder(List.of("doc"), IndexType.INVERTED, params)
                        .withIndexName(name)
                        .withFragmentIds(List.of(fragment.getId()))
                        .build()));
          }
          dataset.commitExistingIndexSegments(name, "doc", segments);
          continue;
        }
        IndexOptions.Builder builder =
            IndexOptions.builder(Collections.singletonList("doc"), IndexType.INVERTED, params)
                .withIndexName(name);
        boolean partial = tokenizer.equals("raw") && coverage.equals("partial");
        if (partial) {
          builder.withFragmentIds(Collections.singletonList(dataset.getFragments().get(0).getId()));
        } else if (tokenizer.equals("raw") && coverage.equals("empty")) {
          builder.train(false);
        }
        Index index = dataset.createIndex(builder.build());
        if (partial) {
          dataset.commitExistingIndexSegments(name, "doc", Collections.singletonList(index));
        }
      }
      return dataset;
    } catch (Throwable error) {
      dataset.close();
      throw error;
    }
  }

  private static List<Integer> readIds(ArrowReader reader) throws Exception {
    List<Integer> ids = new ArrayList<>();
    while (reader.loadNextBatch()) {
      IntVector vector = (IntVector) reader.getVectorSchemaRoot().getVector("id");
      for (int i = 0; i < vector.getValueCount(); i++) {
        ids.add(vector.get(i));
      }
    }
    Collections.sort(ids);
    return ids;
  }

  private static String statisticsIndexName(byte[] statistics) throws Exception {
    CodedInputStream payload = CodedInputStream.newInstance(statistics);
    for (int tag; (tag = payload.readTag()) != 0; ) {
      // FtsGlobalStatisticsProto.corpora = 4; FtsCorpusStatisticsProto.index_name = 1.
      if (tag == 34) {
        CodedInputStream corpus = CodedInputStream.newInstance(payload.readByteArray());
        for (int corpusTag; (corpusTag = corpus.readTag()) != 0; ) {
          if (corpusTag == 10) {
            return corpus.readStringRequireUtf8();
          }
          corpus.skipField(corpusTag);
        }
      } else {
        payload.skipField(tag);
      }
    }
    throw new AssertionError("FTS statistics must identify their logical index");
  }

  @ParameterizedTest
  @MethodSource("matchQueries")
  void testMatchQuery(FullTextQuery query, long expectedTotal) throws Exception {
    runFtsQuery("memory://fts_java_match", query, expectedTotal);
  }

  static Stream<Arguments> matchQueries() {
    return Stream.of(
        Arguments.of(FullTextQuery.match("hello", "doc", DocumentGranularity.ROW), 2L),
        Arguments.of(FullTextQuery.match("cello", "doc"), 0L),
        Arguments.of(FullTextQuery.match("cello", "doc", DocumentGranularity.ROW), 0L),
        Arguments.of(
            FullTextQuery.match(
                "cello", "doc", 1.0f, Optional.of(0), 50, FullTextQuery.Operator.OR, 0),
            0L),
        Arguments.of(
            FullTextQuery.match(
                "cello", "doc", 1.0f, Optional.empty(), 50, FullTextQuery.Operator.OR, 0),
            2L));
  }

  @Test
  void testAssignedBm25ScoresAndSegmentLimits() throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createNamedFtsDataset(allocator, "segments")) {
      FullTextQuery query = FullTextQuery.match("hello", "doc");
      FtsQueryOptions index = FtsQueryOptions.builder().indexName("simple_idx").build();
      String identity = dataset.getSnapshotIdentity().orElseThrow();
      byte[] payload = dataset.getFtsGlobalStatistics(query, index).toBytes();
      IndexedBm25Options options =
          IndexedBm25Options.builder()
              .indexName("simple_idx")
              .statistics(FtsGlobalStatistics.fromBytes(payload))
              .expectedSnapshotIdentity(identity)
              .build();
      assertEquals(64 * 1024 * 1024, options.getMaxImportBytes());

      ScanOptions scan =
          new ScanOptions.Builder()
              .fullTextQuery(query, index)
              .withRowId(true)
              .columns(List.of("_score"))
              .build();
      Map<Long, Float> expected = new HashMap<>();
      try (LanceScanner scanner = dataset.newScan(scan);
          ArrowReader reader = scanner.scanBatches()) {
        while (reader.loadNextBatch()) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          for (int i = 0; i < root.getRowCount(); i++) {
            expected.put(
                (Long) root.getVector("_rowid").getObject(i),
                (Float) root.getVector("_score").getObject(i));
          }
        }
      }
      assertEquals(3, expected.size());
      try (CheckedIndexedBm25 context = dataset.prepareIndexedBm25(query, options)) {
        assertEquals(identity, context.getSnapshotIdentity());
        List<UUID> order = context.getSegmentOrder();
        assertEquals(2, order.size());
        List<UUID> reversed = List.of(order.get(1), order.get(0));
        try (ArrowReader reader = context.searchIndexedSegments(reversed, 1)) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          assertEquals(
              identity, root.getSchema().getCustomMetadata().get("lance.fts.snapshot_identity"));
          assertEquals("1", root.getSchema().getCustomMetadata().get("lance.fts.segment_limit"));
          int count = 0;
          while (reader.loadNextBatch()) {
            for (int i = 0; i < root.getRowCount(); i++) {
              assertEquals((long) count, root.getVector("segment_ordinal").getObject(i));
              assertEquals(
                  order.get(count).toString(),
                  root.getVector("segment_uuid").getObject(i).toString());
              assertEquals(0L, root.getVector("segment_rank").getObject(i));
              assertEquals(
                  expected.get(root.getVector("row_id").getObject(i)),
                  root.getVector("score").getObject(i));
              count++;
            }
          }
          assertEquals(2, count);
        }

        for (UUID segment : order) {
          try (ArrowReader reader = context.searchIndexedSegments(List.of(segment))) {
            while (reader.loadNextBatch()) {
              VectorSchemaRoot root = reader.getVectorSchemaRoot();
              for (int i = 0; i < root.getRowCount(); i++) {
                assertEquals(
                    segment.toString(), root.getVector("segment_uuid").getObject(i).toString());
                assertEquals(
                    expected.remove(root.getVector("row_id").getObject(i)),
                    root.getVector("score").getObject(i));
              }
            }
          }
        }
        assertTrue(expected.isEmpty());
      }
    }
  }

  @Test
  void testCheckedBm25RejectsMismatchedInputs() throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createNamedFtsDataset(allocator, "full")) {
      FullTextQuery query = FullTextQuery.match("hello", "doc");
      FtsGlobalStatistics stats = dataset.getFtsGlobalStatistics(query);
      String identity = dataset.getSnapshotIdentity().orElseThrow();
      IndexedBm25Options.Builder builder =
          IndexedBm25Options.builder()
              .indexName("simple_idx")
              .statistics(stats)
              .expectedSnapshotIdentity(identity);
      IndexedBm25Options options = builder.build();
      assertThrows(IllegalArgumentException.class, () -> builder.maxImportBytes(0));
      assertThrows(
          IllegalArgumentException.class,
          () -> dataset.prepareIndexedBm25(query, builder.maxImportBytes(1).build()));
      builder.maxImportBytes(options.getMaxImportBytes());
      assertThrows(
          IllegalArgumentException.class,
          () ->
              dataset.prepareIndexedBm25(query, builder.expectedSnapshotIdentity("wrong").build()));
      builder.expectedSnapshotIdentity(identity);
      assertThrows(
          IllegalArgumentException.class,
          () -> dataset.prepareIndexedBm25(query, builder.indexName("raw_idx").build()));
      assertThrows(
          UnsupportedOperationException.class,
          () -> dataset.prepareIndexedBm25(FullTextQuery.phrase("hello", "doc"), options));

      try (CheckedIndexedBm25 context = dataset.prepareIndexedBm25(query, options)) {
        List<UUID> order = context.getSegmentOrder();
        UUID id = order.get(0);
        assertThrows(
            IllegalArgumentException.class, () -> context.searchIndexedSegments(order, -1));
        assertThrows(
            IllegalArgumentException.class,
            () -> context.searchIndexedSegments(List.of(id, id), 0));
        assertThrows(
            IllegalArgumentException.class,
            () -> context.searchIndexedSegments(List.of(id, UUID.randomUUID()), 1));
        try (ArrowReader reader = context.searchIndexedSegments(order, 0);
            ArrowReader empty = context.searchIndexedSegments(List.of())) {
          assertEquals(5, reader.getVectorSchemaRoot().getFieldVectors().size());
          assertEquals(0, countCandidates(reader));
          assertEquals(0, countCandidates(empty));
        }
        try (ArrowReader reader = context.searchIndexedSegments(order)) {
          context.close();
          assertThrows(IllegalStateException.class, () -> context.searchIndexedSegments(order));
          assertEquals(3, countCandidates(reader));
        }
      }
    }
  }

  @Test
  void testCheckedBm25ExcludesUnindexedTail() throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createNamedFtsDataset(allocator, "partial")) {
      FullTextQuery query = FullTextQuery.match("hello", "doc");
      FtsQueryOptions index = FtsQueryOptions.builder().indexName("raw_idx").build();
      IndexedBm25Options options =
          IndexedBm25Options.builder()
              .indexName("raw_idx")
              .statistics(dataset.getFtsGlobalStatistics(query, index))
              .expectedSnapshotIdentity(dataset.getSnapshotIdentity().orElseThrow())
              .build();
      // Only row 2 matches with the raw analyzer, and only rows 0 and 1 are indexed.
      try (CheckedIndexedBm25 context = dataset.prepareIndexedBm25(query, options);
          ArrowReader reader = context.searchIndexedSegments(context.getSegmentOrder())) {
        assertEquals(0, countCandidates(reader));
      }
    }
  }

  private static int countCandidates(ArrowReader reader) throws Exception {
    int count = 0;
    while (reader.loadNextBatch()) {
      count += reader.getVectorSchemaRoot().getRowCount();
    }
    return count;
  }

  @ParameterizedTest
  @MethodSource("globalStatisticsQueries")
  void testGetFtsGlobalStatistics(FullTextQuery query, long expectedTotal) throws Exception {
    runFtsQuery("memory://", query, expectedTotal, true);
  }

  static Stream<Arguments> globalStatisticsQueries() {
    return Stream.of(
        Arguments.of(FullTextQuery.match("hello", "doc", DocumentGranularity.ROW), 2L),
        Arguments.of(FullTextQuery.phrase("hello world", "doc", 0), 1L),
        Arguments.of(
            FullTextQuery.boost(
                FullTextQuery.match("hello", "doc"), FullTextQuery.match("world", "doc"), 0.3f),
            2L));
  }

  @Test
  void testFtsGlobalStatisticsTransport() {
    byte[] original = {1, 2, 3};
    FtsGlobalStatistics statistics = FtsGlobalStatistics.fromBytes(original);
    original[0] = 9;
    assertArrayEquals(new byte[] {1, 2, 3}, statistics.toBytes());
    byte[] exported = statistics.toBytes();
    exported[1] = 9;
    assertArrayEquals(new byte[] {1, 2, 3}, statistics.toBytes());
    assertThrows(NullPointerException.class, () -> FtsGlobalStatistics.fromBytes(null));
    assertThrows(IllegalArgumentException.class, () -> FtsGlobalStatistics.fromBytes(new byte[0]));
  }

  @Test
  void testJiebaTokenizer() throws Exception {
    ScalarIndexParams indexParams =
        InvertedIndexParams.builder()
            .baseTokenizer("jieba/default")
            .stem(false)
            .removeStopWords(false)
            .build();

    runFtsQuery(
        "memory://fts_java_jieba",
        FullTextQuery.match("我们", "doc"),
        1L,
        Arrays.asList("我们都有光明的前途", "光明的前途"),
        indexParams);
  }

  @Test
  void testCodeAnalyzerBuilderCreatesIndex() throws Exception {
    ScalarIndexParams indexParams = InvertedIndexParams.builder().analyzer("code").build();

    runFtsQuery(
        "memory://fts_java_code_analyzer",
        FullTextQuery.match("helloWorld", "doc"),
        1L,
        Arrays.asList("helloWorld", "other_value"),
        indexParams);
  }

  @Test
  void testExplicitListElementGranularityReachesRustRouting() {
    RuntimeException error =
        assertThrows(
            RuntimeException.class,
            () ->
                runFtsQuery(
                    "memory://fts_java_list_element_validation",
                    FullTextQuery.match("hello", "doc", DocumentGranularity.LIST_ELEMENT),
                    0L));
    assertTrue(error.getMessage().contains("requested ListElement"), error.getMessage());
    assertTrue(error.getMessage().contains("'doc_idx' (Row)"), error.getMessage());
  }

  @Test
  void testPhraseQuery() throws Exception {
    runFtsQuery("memory://fts_java_phrase", FullTextQuery.phrase("hello world", "doc", 0), 1L);
  }

  @Test
  void testPhraseQueryWithoutPositions() throws Exception {
    List<String> documents = Arrays.asList("hello world", "world hello", "hello big world");
    ScalarIndexParams indexParams = InvertedIndexParams.builder().withPosition(false).build();
    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class,
            () ->
                runFtsQuery(
                    "memory://fts_java_phrase_no_positions",
                    FullTextQuery.phrase("hello world", "doc"),
                    1L,
                    documents,
                    indexParams));
    assertTrue(error.getMessage().contains("with_position=True"), error.getMessage());

    runFtsQuery(
        "memory://fts_java_phrase_text_fallback",
        FullTextQuery.phrase("hello world", "doc", 0, true),
        1L,
        documents,
        indexParams);
  }

  @Test
  void testBoostQuery() throws Exception {
    FullTextQuery positive = FullTextQuery.match("hello", "doc");
    FullTextQuery negative = FullTextQuery.match("world", "doc");
    FullTextQuery boosted = FullTextQuery.boost(positive, negative, 0.3f);

    runFtsQuery("memory://fts_java_boost", boosted, 2L);
  }

  @Test
  void testMultiMatch() throws Exception {
    FullTextQuery multiMatch = FullTextQuery.multiMatch("hello", Arrays.asList("doc", "title"));
    runFtsQuery("memory://fts_java_multimatch", multiMatch, 3);
  }

  @Test
  void testCombinedFields() throws Exception {
    // "hello" appears in doc or title of every row, so all 3 match.
    FullTextQuery combined = FullTextQuery.combinedFields("hello", Arrays.asList("doc", "title"));
    runFtsQuery("memory://fts_java_combined", combined, 3);
  }

  @Test
  void testCombinedFieldsAndMatchesAcrossColumns() throws Exception {
    // Rows 0 and 1 have "hello" only in doc and "bye" only in title. With AND, only a query
    // that treats both columns as one field can match them; multiMatch requires every term in a
    // single column and finds nothing.
    FullTextQuery combined =
        FullTextQuery.combinedFields(
            "hello bye",
            Arrays.asList("doc", "title"),
            Arrays.asList(2.0f, 1.0f),
            FullTextQuery.Operator.AND);
    runFtsQuery("memory://fts_java_combined_and", combined, 2L);

    FullTextQuery multiMatch =
        FullTextQuery.multiMatch(
            "hello bye", Arrays.asList("doc", "title"), null, FullTextQuery.Operator.AND);
    runFtsQuery("memory://fts_java_multimatch_and", multiMatch, 0L);
  }

  @Test
  void testCombinedFieldsInvalidBoostPropagates() {
    // Boost validation lives in the Rust core and must surface across the JNI boundary.
    FullTextQuery combined =
        FullTextQuery.combinedFields(
            "hello",
            Arrays.asList("doc", "title"),
            Arrays.asList(0.5f, 1.0f),
            FullTextQuery.Operator.OR);
    IllegalArgumentException ex =
        assertThrows(
            IllegalArgumentException.class,
            () -> runFtsQuery("memory://fts_java_combined_bad_boost", combined, 0L));
    assertTrue(ex.getMessage().contains("combined_fields boost for column 'doc'"), ex.getMessage());
  }

  @Test
  void testBooleanQuery() throws Exception {
    FullTextQuery.MatchQuery shouldMatch =
        (FullTextQuery.MatchQuery) FullTextQuery.match("hello", "doc");
    FullTextQuery.MatchQuery mustNotMatch =
        (FullTextQuery.MatchQuery) FullTextQuery.match("lance", "doc");

    FullTextQuery.BooleanClause shouldClause =
        new FullTextQuery.BooleanClause(FullTextQuery.Occur.SHOULD, shouldMatch);
    FullTextQuery.BooleanClause mustNotClause =
        new FullTextQuery.BooleanClause(FullTextQuery.Occur.MUST_NOT, mustNotMatch);

    FullTextQuery booleanQuery =
        FullTextQuery.booleanQuery(Arrays.asList(shouldClause, mustNotClause));

    runFtsQuery("memory://fts_java_boolean", booleanQuery, 1L);
  }

  private void runFtsQuery(String uri, FullTextQuery query, long expectedTotal) throws Exception {
    runFtsQuery(uri, query, expectedTotal, false);
  }

  private void runFtsQuery(
      String uri, FullTextQuery query, long expectedTotal, boolean verifyGlobalStatistics)
      throws Exception {
    ScalarIndexParams indexParams =
        ScalarIndexParams.create(
            "inverted",
            "{\"base_tokenizer\":\"simple\",\"language\":\"English\",\"with_position\":true}");
    runFtsQuery(
        uri,
        query,
        expectedTotal,
        Arrays.asList("hello world", "hello lance", "other text"),
        indexParams,
        verifyGlobalStatistics);
  }

  private void runFtsQuery(
      String uri,
      FullTextQuery query,
      long expectedTotal,
      List<String> documents,
      ScalarIndexParams scalarParams)
      throws Exception {
    runFtsQuery(uri, query, expectedTotal, documents, scalarParams, false);
  }

  private void runFtsQuery(
      String uri,
      FullTextQuery query,
      long expectedTotal,
      List<String> documents,
      ScalarIndexParams scalarParams,
      boolean verifyGlobalStatistics)
      throws Exception {

    Schema schema =
        new Schema(
            Arrays.asList(
                Field.nullable("doc", ArrowType.Utf8.INSTANCE),
                Field.nullable("title", ArrowType.Utf8.INSTANCE)),
            null);

    try (BufferAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
        VarCharVector docVector = (VarCharVector) root.getVector("doc");
        VarCharVector titleVector = (VarCharVector) root.getVector("title");

        docVector.allocateNew();
        titleVector.allocateNew();
        List<String> titles = Arrays.asList("bye world", "bye lance", "say hello");
        for (int i = 0; i < documents.size(); i++) {
          docVector.setSafe(i, documents.get(i).getBytes(StandardCharsets.UTF_8));
          titleVector.setSafe(i, titles.get(i).getBytes(StandardCharsets.UTF_8));
        }
        root.setRowCount(documents.size());

        ByteArrayOutputStream out = new ByteArrayOutputStream();
        try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
          writer.start();
          writer.writeBatch();
          writer.end();
        }

        byte[] arrowData = out.toByteArray();
        ByteArrayInputStream in = new ByteArrayInputStream(arrowData);
        try (ArrowStreamReader reader = new ArrowStreamReader(in, allocator);
            ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
          Data.exportArrayStream(allocator, reader, stream);

          WriteParams writeParams =
              new WriteParams.Builder().withMode(WriteParams.WriteMode.CREATE).build();

          try (Dataset dataset = Dataset.create(allocator, stream, uri, writeParams)) {
            IndexParams indexParams =
                IndexParams.builder().setScalarIndexParams(scalarParams).build();

            dataset.createIndex(
                IndexOptions.builder(
                        Collections.singletonList("doc"), IndexType.INVERTED, indexParams)
                    .withIndexName("doc_idx")
                    .build());

            dataset.createIndex(
                IndexOptions.builder(
                        Collections.singletonList("title"), IndexType.INVERTED, indexParams)
                    .withIndexName("title_idx")
                    .build());

            if (verifyGlobalStatistics) {
              FtsGlobalStatistics statistics = dataset.getFtsGlobalStatistics(query);
              byte[] encoded = statistics.toBytes();
              assertTrue(encoded.length > 0);
              assertArrayEquals(encoded, FtsGlobalStatistics.fromBytes(encoded).toBytes());
              assertArrayEquals(encoded, dataset.getFtsGlobalStatistics(query).toBytes());
              RuntimeException error =
                  assertThrows(
                      RuntimeException.class,
                      () ->
                          dataset.getFtsGlobalStatistics(
                              FullTextQuery.multiMatch("hello", Arrays.asList("doc", "title"))));
              assertTrue(
                  error.getMessage().contains("requires exactly one indexed column"),
                  error.getMessage());
              assertThrows(NullPointerException.class, () -> dataset.getFtsGlobalStatistics(null));
            }

            ScanOptions scanOptions = new ScanOptions.Builder().fullTextQuery(query).build();

            try (LanceScanner scanner = dataset.newScan(scanOptions)) {
              long total = 0L;
              try (ArrowReader arrowReader = scanner.scanBatches()) {
                while (arrowReader.loadNextBatch()) {
                  total += arrowReader.getVectorSchemaRoot().getRowCount();
                }
              }
              assertEquals(expectedTotal, total);
            }
          }
        }
      }
    }
  }
}
