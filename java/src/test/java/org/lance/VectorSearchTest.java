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

import org.lance.index.DistanceType;
import org.lance.index.IndexDescription;
import org.lance.index.IndexParams;
import org.lance.index.IndexType;
import org.lance.index.scalar.ScalarIndexParams;
import org.lance.index.vector.HnswBuildParams;
import org.lance.index.vector.IvfBuildParams;
import org.lance.index.vector.SQBuildParams;
import org.lance.index.vector.VectorIndexParams;
import org.lance.ipc.AsyncScanner;
import org.lance.ipc.LanceScanner;
import org.lance.ipc.Query;
import org.lance.ipc.ScanOptions;

import org.apache.arrow.dataset.scanner.Scanner;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.Float4Vector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.FloatingPointPrecision;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.*;

// Creates a dataset with 5 batches where each batch has 80 rows
//
// The dataset has the following columns:
//
//  i   - i32      : [0, 1, ..., 399]
//  s   - &str     : ["s-0", "s-1", ..., "s-399"]
//  vec - [f32; 32]: [[0, 1, ... 31], [32, ..., 63], ... [..., (80 * 5 * 32) - 1]]
//
// An IVF-PQ index with 2 partitions is trained on this data
public class VectorSearchTest {
  @TempDir Path tempDir;

  @Test
  void testHybridDatasetSql() throws Exception {
    String queryVector = String.join(",", Collections.nCopies(32, "0"));
    String sql =
        "SELECT i, _relevance_score FROM hybrid('dataset', "
            + "'{\"column\":\"vec\",\"q\":["
            + queryVector
            + "]}', "
            + "'{\"match\":{\"column\":\"s\",\"terms\":\"1\"}}', "
            + "'{\"vector_candidates\":1,\"fts_candidates\":1,\"limit\":1,\"filter\":\"i = 1\"}')";
    try (TestVectorDataset fixture = new TestVectorDataset(tempDir.resolve("hybrid_sql"));
        Dataset data = fixture.create();
        ArrowReader reader = data.sql(sql).intoBatchRecords()) {
      assertTrue(reader.loadNextBatch());
      VectorSchemaRoot root = reader.getVectorSchemaRoot();
      assertEquals(1, root.getRowCount());
      assertEquals(1, root.getVector("i").getObject(0));
      assertEquals(2.0 / 61.0, (double) root.getVector("_relevance_score").getObject(0), 1e-12);
      assertFalse(reader.loadNextBatch());
    }
  }

  @Test
  void test_create_index() throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("test_create_index"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        testVectorDataset.createIndex(dataset);
        List<String> indexes = dataset.listIndexes();
        assertEquals(1, indexes.size());
        assertEquals(TestVectorDataset.indexName, indexes.get(0));
      }
    }
  }

  @Test
  void search_invalid_vector() throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("search_invalid_vector"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        float[] key = new float[30];
        for (int i = 0; i < 30; i++) {
          key[i] = (float) (i + 30);
        }
        ScanOptions options =
            new ScanOptions.Builder()
                .nearest(
                    new Query.Builder()
                        .setColumn(TestVectorDataset.vectorColumnName)
                        .setKey(key)
                        .setK(5)
                        .setUseIndex(false)
                        .build())
                .build();
        assertThrows(
            IllegalArgumentException.class,
            () -> {
              try (Scanner scanner = dataset.newScan(options)) {
                try (ArrowReader reader = scanner.scanBatches()) {
                  reader.loadNextBatch();
                }
              }
            });
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void test_knn(boolean createVectorIndex) throws Exception {
    try (TestVectorDataset testVectorDataset = new TestVectorDataset(tempDir.resolve("test_knn"))) {
      try (Dataset dataset = testVectorDataset.create()) {

        if (createVectorIndex) {
          testVectorDataset.createIndex(dataset);
        }
        float[] key = new float[32];
        for (int i = 0; i < 32; i++) {
          key[i] = (float) (i + 32);
        }
        ScanOptions options =
            new ScanOptions.Builder()
                .nearest(
                    new Query.Builder()
                        .setColumn(TestVectorDataset.vectorColumnName)
                        .setKey(key)
                        .setK(5)
                        .setUseIndex(createVectorIndex)
                        .build())
                .build();
        try (Scanner scanner = dataset.newScan(options)) {
          try (ArrowReader reader = scanner.scanBatches()) {
            VectorSchemaRoot root = reader.getVectorSchemaRoot();
            System.out.println("Schema:");
            assertTrue(reader.loadNextBatch(), "Expected at least one batch");

            assertEquals(5, root.getRowCount(), "Expected 5 results");

            assertEquals(4, root.getSchema().getFields().size(), "Expected 4 columns");
            assertEquals("i", root.getSchema().getFields().get(0).getName());
            assertEquals("s", root.getSchema().getFields().get(1).getName());
            assertEquals(
                TestVectorDataset.vectorColumnName, root.getSchema().getFields().get(2).getName());
            assertEquals("_distance", root.getSchema().getFields().get(3).getName());

            IntVector iVector = (IntVector) root.getVector("i");
            Set<Integer> expectedI = new HashSet<>(Arrays.asList(1, 81, 161, 241, 321));
            Set<Integer> actualI = new HashSet<>();
            for (int i = 0; i < iVector.getValueCount(); i++) {
              actualI.add(iVector.get(i));
            }
            assertEquals(expectedI, actualI, "Unexpected values in 'i' column");

            Float4Vector distanceVector = (Float4Vector) root.getVector("_distance");
            float prevDistance = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < distanceVector.getValueCount(); i++) {
              float distance = distanceVector.get(i);
              assertTrue(distance >= prevDistance, "Distances should be in ascending order");
              prevDistance = distance;
            }

            assertFalse(reader.loadNextBatch(), "Expected only one batch");
          }
        }
      }
    }
  }

  @ParameterizedTest
  @CsvSource({"false, 1, false", "false, 3, true", "true, 1, false", "true, 3, true"})
  void test_sq_quantized_refinement(boolean hnsw, int factor, boolean exact) throws Exception {
    try (TestVectorDataset fixture = new TestVectorDataset(tempDir.resolve("sq_refinement"));
        Dataset dataset = fixture.create()) {
      VectorIndexParams.Builder params =
          new VectorIndexParams.Builder(new IvfBuildParams.Builder().setNumPartitions(2).build())
              .setDistanceType(DistanceType.L2)
              .setSqParams(new SQBuildParams.Builder().build());
      if (hnsw) {
        params.setHnswParams(new HnswBuildParams.Builder().build());
      }
      dataset.createIndex(
          Collections.singletonList(TestVectorDataset.vectorColumnName),
          IndexType.VECTOR,
          Optional.of("sq"),
          IndexParams.builder().setVectorIndexParams(params.build()).build(),
          true);
      float[] key = new float[32];
      for (int i = 0; i < key.length; i++) {
        key[i] = 32 + i;
      }
      Query.Builder query =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(key)
              .setK(5)
              .setNprobes(2)
              .setQuantizedRefineFactor(factor)
              .setEf(5 * factor * (exact ? 2 : 1));
      if (exact) {
        query.setRefineFactor(2);
      }
      ScanOptions options =
          new ScanOptions.Builder()
              .columns(Collections.singletonList("i"))
              .nearest(query.build())
              .build();
      try (Scanner scanner = dataset.newScan(options);
          ArrowReader reader = scanner.scanBatches()) {
        assertTrue(reader.loadNextBatch());
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        assertEquals(5, root.getRowCount());
        IntVector ids = (IntVector) root.getVector("i");
        Set<Integer> actual = new HashSet<>();
        for (int i = 0; i < ids.getValueCount(); i++) {
          actual.add(ids.get(i));
        }
        assertEquals(new HashSet<>(Arrays.asList(1, 81, 161, 241, 321)), actual);
        Float4Vector distances = (Float4Vector) root.getVector("_distance");
        for (int i = 0; i < distances.getValueCount(); i++) {
          assertTrue(Float.isFinite(distances.get(i)));
          if (exact) {
            assertEquals(0.0f, distances.get(i));
          }
        }
      }
      if (hnsw) {
        ScanOptions invalid =
            new ScanOptions.Builder()
                .nearest(query.setEf(5 * factor * (exact ? 2 : 1) - 1).build())
                .build();
        IllegalArgumentException error =
            assertThrows(
                IllegalArgumentException.class,
                () -> {
                  try (Scanner scanner = dataset.newScan(invalid);
                      ArrowReader reader = scanner.scanBatches()) {
                    reader.loadNextBatch();
                  }
                });
        assertTrue(
            error.getMessage().contains("quantized refinement candidate count"),
            error.getMessage());
      }
    }
  }

  @Test
  void test_quantized_refine_rejects_unsupported_index() throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("test_quantized_refine_rejects_unsupported_index"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        testVectorDataset.createIndex(dataset);
        ScanOptions options =
            new ScanOptions.Builder()
                .nearest(
                    new Query.Builder()
                        .setColumn(TestVectorDataset.vectorColumnName)
                        .setKey(new float[32])
                        .setK(5)
                        .setQuantizedRefineFactor(2)
                        .build())
                .build();

        UnsupportedOperationException error =
            assertThrows(
                UnsupportedOperationException.class,
                () -> {
                  try (Scanner scanner = dataset.newScan(options);
                      ArrowReader reader = scanner.scanBatches()) {
                    reader.loadNextBatch();
                  }
                });
        assertTrue(
            error.getMessage().contains("requires an IVF_RQ flat, IVF_SQ, or IVF_HNSW_SQ index"),
            error.getMessage());
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void test_knn_with_distance_range(boolean createVectorIndex) throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("test_knn_with_distance_range"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        if (createVectorIndex) {
          IndexParams params =
              IndexParams.builder()
                  .setVectorIndexParams(VectorIndexParams.ivfFlat(2, DistanceType.L2))
                  .build();
          dataset.createIndex(
              Arrays.asList(TestVectorDataset.vectorColumnName),
              IndexType.VECTOR,
              Optional.of(TestVectorDataset.indexName),
              params,
              true);
        }

        float[] key = new float[32];
        for (int i = 0; i < 32; i++) {
          key[i] = i;
        }

        ScanOptions options =
            new ScanOptions.Builder()
                .nearest(
                    new Query.Builder()
                        .setColumn(TestVectorDataset.vectorColumnName)
                        .setKey(key)
                        .setK(400)
                        .setLowerBound(32768.0f)
                        .setUpperBound(131072.0f)
                        .setNprobes(2)
                        .setUseIndex(createVectorIndex)
                        .build())
                .build();

        try (Scanner scanner = dataset.newScan(options);
            ArrowReader reader = scanner.scanBatches()) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          assertTrue(reader.loadNextBatch(), "Expected distance-range matches");

          IntVector iVector = (IntVector) root.getVector("i");
          Set<Integer> actualI = new HashSet<>();
          for (int i = 0; i < iVector.getValueCount(); i++) {
            actualI.add(iVector.get(i));
          }
          assertEquals(
              new HashSet<>(Arrays.asList(1, 81, 161, 241, 321)),
              actualI,
              "Distance range should include its lower bound and exclude its upper bound");

          Float4Vector distanceVector = (Float4Vector) root.getVector("_distance");
          for (int i = 0; i < distanceVector.getValueCount(); i++) {
            float distance = distanceVector.get(i);
            assertTrue(distance >= 32768.0f);
            assertTrue(distance < 131072.0f);
          }
          assertFalse(reader.loadNextBatch(), "Expected only one batch");
        }
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void test_batch_knn(boolean createVectorIndex) throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("test_batch_knn"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        if (createVectorIndex) {
          testVectorDataset.createIndex(dataset);
        }

        // Two query vectors, each an exact match for a distinct set of rows. Every
        // fragment repeats the same per-row vectors, so each query has exactly five
        // distance-0 matches across the dataset.
        float[] key0 = new float[32];
        float[] key1 = new float[32];
        for (int i = 0; i < 32; i++) {
          key0[i] = (float) (i + 32); // matches rows with i in {1, 81, 161, 241, 321}
          key1[i] = (float) i; // matches rows with i in {0, 80, 160, 240, 320}
        }
        int k = 5;
        ScanOptions options =
            new ScanOptions.Builder()
                .nearest(
                    new Query.Builder()
                        .setColumn(TestVectorDataset.vectorColumnName)
                        .setKeys(new float[][] {key0, key1})
                        .setK(k)
                        .setUseIndex(createVectorIndex)
                        .build())
                .build();
        try (Scanner scanner = dataset.newScan(options)) {
          try (ArrowReader reader = scanner.scanBatches()) {
            VectorSchemaRoot root = reader.getVectorSchemaRoot();
            assertTrue(reader.loadNextBatch(), "Expected at least one batch");

            // A batch query prepends a non-nullable query_index column.
            assertEquals(5, root.getSchema().getFields().size(), "Expected 5 columns");
            assertEquals("query_index", root.getSchema().getFields().get(0).getName());
            assertEquals("i", root.getSchema().getFields().get(1).getName());
            assertEquals("s", root.getSchema().getFields().get(2).getName());
            assertEquals(
                TestVectorDataset.vectorColumnName, root.getSchema().getFields().get(3).getName());
            assertEquals("_distance", root.getSchema().getFields().get(4).getName());

            // N query vectors, up to k results each.
            assertEquals(2 * k, root.getRowCount(), "Expected N * k results");

            IntVector queryIndexVector = (IntVector) root.getVector("query_index");
            IntVector iVector = (IntVector) root.getVector("i");
            Float4Vector distanceVector = (Float4Vector) root.getVector("_distance");

            Set<Integer> query0I = new HashSet<>();
            Set<Integer> query1I = new HashSet<>();
            float prevDistance = Float.NEGATIVE_INFINITY;
            int prevQueryIndex = 0;
            for (int row = 0; row < root.getRowCount(); row++) {
              int queryIndex = queryIndexVector.get(row);
              assertTrue(queryIndex == 0 || queryIndex == 1, "Unexpected query_index");
              // Rows are grouped by query_index; distance ascends within each group.
              assertTrue(queryIndex >= prevQueryIndex, "Rows should be grouped by query_index");
              if (queryIndex != prevQueryIndex) {
                prevDistance = Float.NEGATIVE_INFINITY;
              }
              float distance = distanceVector.get(row);
              assertTrue(distance >= prevDistance, "Distances should ascend within a query group");
              prevDistance = distance;
              prevQueryIndex = queryIndex;

              if (queryIndex == 0) {
                query0I.add(iVector.get(row));
              } else {
                query1I.add(iVector.get(row));
              }
            }

            assertEquals(
                new HashSet<>(Arrays.asList(1, 81, 161, 241, 321)),
                query0I,
                "Unexpected matches for query 0");
            assertEquals(
                new HashSet<>(Arrays.asList(0, 80, 160, 240, 320)),
                query1I,
                "Unexpected matches for query 1");

            assertFalse(reader.loadNextBatch(), "Expected only one batch");
          }
        }
      }
    }
  }

  @Test
  void test_batch_knn_rejects_invalid_keys() {
    Query.Builder builder = new Query.Builder().setColumn(TestVectorDataset.vectorColumnName);
    // An empty batch has no query vectors.
    assertThrows(IllegalArgumentException.class, () -> builder.setKeys(new float[][] {}));
    // Ragged rows: query vectors must all share one dimension.
    assertThrows(
        IllegalArgumentException.class,
        () -> builder.setKeys(new float[][] {{1.0f, 2.0f}, {1.0f, 2.0f, 3.0f}}));
    // vectors x dimensions overflowing the flattened int-indexed buffer is rejected up front.
    // Every row aliases one array, so this costs well under 1 MB.
    float[] row = new float[1 << 15];
    float[][] oversized = new float[1 << 16][];
    Arrays.fill(oversized, row);
    assertThrows(IllegalArgumentException.class, () -> builder.setKeys(oversized));
  }

  @Test
  void test_batch_knn_rejects_multivector_column() {
    // A list-shaped query against a List<FixedSizeList> column is one multivector query in
    // the core, which cannot honor the setKeys batch contract (per-query results with
    // query_index), so the binding must reject it rather than silently change semantics.
    Field vectorItem =
        new Field(
            "item",
            FieldType.nullable(new ArrowType.FloatingPoint(FloatingPointPrecision.SINGLE)),
            null);
    Field vector =
        new Field(
            "item",
            FieldType.nullable(new ArrowType.FixedSizeList(4)),
            Collections.singletonList(vectorItem));
    Field multivector =
        new Field(
            "mv", FieldType.nullable(new ArrowType.List()), Collections.singletonList(vector));
    Schema schema = new Schema(Collections.singletonList(multivector));
    String datasetPath = tempDir.resolve("test_batch_knn_multivector").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            Dataset.create(allocator, datasetPath, schema, new WriteParams.Builder().build())) {
      ScanOptions options =
          new ScanOptions.Builder()
              .nearest(
                  new Query.Builder()
                      .setColumn("mv")
                      .setKeys(new float[][] {{1f, 2f, 3f, 4f}, {5f, 6f, 7f, 8f}})
                      .setK(1)
                      .build())
              .build();
      IllegalArgumentException error =
          assertThrows(IllegalArgumentException.class, () -> dataset.newScan(options));
      assertTrue(
          error.getMessage().contains("not supported on multivector column 'mv'"),
          "Unexpected error message: " + error.getMessage());
    }
  }

  @Test
  void test_knn_with_new_data() throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("test_knn_with_new_data"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        testVectorDataset.createIndex(dataset);
      }

      float[] key = new float[32];
      Arrays.fill(key, 0.0f);
      // Set k larger than the number of new rows
      int k = 20;

      List<TestCase> cases = new ArrayList<>();
      List<Optional<String>> filters = Arrays.asList(Optional.empty(), Optional.of("i > 100"));
      List<Optional<Integer>> limits = Arrays.asList(Optional.empty(), Optional.of(10));

      for (Optional<String> filter : filters) {
        for (Optional<Integer> limit : limits) {
          for (boolean useIndex : new boolean[] {true, false}) {
            cases.add(new TestCase(filter, limit, useIndex));
          }
        }
      }

      // Validate all cases
      try (Dataset dataset = testVectorDataset.appendNewData()) {
        for (TestCase testCase : cases) {
          ScanOptions.Builder optionsBuilder =
              new ScanOptions.Builder()
                  .nearest(
                      new Query.Builder()
                          .setColumn(TestVectorDataset.vectorColumnName)
                          .setKey(key)
                          .setK(k)
                          .setUseIndex(testCase.useIndex)
                          .build());

          testCase.filter.ifPresent(optionsBuilder::filter);
          testCase.limit.ifPresent(optionsBuilder::limit);

          ScanOptions options = optionsBuilder.build();

          try (Scanner scanner = dataset.newScan(options)) {
            try (ArrowReader reader = scanner.scanBatches()) {
              VectorSchemaRoot root = reader.getVectorSchemaRoot();
              assertTrue(reader.loadNextBatch(), "Expected at least one batch");

              if (testCase.filter.isPresent()) {
                int resultRows = root.getRowCount();
                int expectedRows = testCase.limit.orElse(k);
                assertTrue(
                    resultRows <= expectedRows,
                    "Expected less than or equal to " + expectedRows + " rows, got " + resultRows);
              } else {
                assertEquals(
                    testCase.limit.orElse(k), root.getRowCount(), "Unexpected number of rows");
              }

              // Top one should be the first value of new data
              IntVector iVector = (IntVector) root.getVector("i");
              assertEquals(
                  400, iVector.get(0), "First result should be the first value of new data");

              // Check if distances are in ascending order
              Float4Vector distanceVector = (Float4Vector) root.getVector("_distance");
              float prevDistance = Float.NEGATIVE_INFINITY;
              for (int i = 0; i < distanceVector.getValueCount(); i++) {
                float distance = distanceVector.get(i);
                assertTrue(distance >= prevDistance, "Distances should be in ascending order");
                prevDistance = distance;
              }

              assertFalse(reader.loadNextBatch(), "Expected only one batch");
            }
          }
        }
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void test_knn_with_fragment(boolean createVectorIndex) throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("test_knn_with_fragment"))) {
      try (Dataset dataset = testVectorDataset.create()) {

        if (createVectorIndex) {
          testVectorDataset.createIndex(dataset);
        }
        List<Integer> fragmentIds = new ArrayList<>(Arrays.asList(3, 4));
        float[] key = new float[32];
        for (int i = 0; i < 32; i++) {
          key[i] = (float) (i + 32);
        }
        ScanOptions options =
            new ScanOptions.Builder()
                .fragmentIds(fragmentIds)
                .prefilter(true)
                .nearest(
                    new Query.Builder()
                        .setColumn(TestVectorDataset.vectorColumnName)
                        .setKey(key)
                        .setK(6)
                        .setUseIndex(createVectorIndex)
                        .build())
                .build();
        try (Scanner scanner = dataset.newScan(options)) {
          try (ArrowReader reader = scanner.scanBatches()) {
            VectorSchemaRoot root = reader.getVectorSchemaRoot();
            System.out.println("Schema:");
            assertTrue(reader.loadNextBatch(), "Expected at least one batch");

            assertEquals(6, root.getRowCount(), "Expected 6 results");

            assertEquals(4, root.getSchema().getFields().size(), "Expected 4 columns");
            assertEquals("i", root.getSchema().getFields().get(0).getName());
            assertEquals("s", root.getSchema().getFields().get(1).getName());
            assertEquals(
                TestVectorDataset.vectorColumnName, root.getSchema().getFields().get(2).getName());
            assertEquals("_distance", root.getSchema().getFields().get(3).getName());

            IntVector iVector = (IntVector) root.getVector("i");
            Set<Integer> expectedI = new HashSet<>(Arrays.asList(240, 320, 241, 321, 242, 322));
            Set<Integer> actualI = new HashSet<>();
            for (int i = 0; i < iVector.getValueCount(); i++) {
              actualI.add(iVector.get(i));
            }
            assertEquals(expectedI, actualI, "Unexpected values in 'i' column");

            Float4Vector distanceVector = (Float4Vector) root.getVector("_distance");
            float prevDistance = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < distanceVector.getValueCount(); i++) {
              float distance = distanceVector.get(i);
              assertTrue(distance >= prevDistance, "Distances should be in ascending order");
              prevDistance = distance;
            }

            assertFalse(reader.loadNextBatch(), "Expected only one batch");
          }
        }
      }
    }
  }

  @Test
  void test_knn_with_new_data_with_fragment() throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("test_knn_with_new_data_with_fragment"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        testVectorDataset.createIndex(dataset);
      }
      List<Integer> fragmentIds = new ArrayList<>(Arrays.asList(3, 4));
      float[] key = new float[32];
      for (int i = 0; i < 32; i++) {
        key[i] = (float) (i + 32);
      }
      ScanOptions options =
          new ScanOptions.Builder()
              .fragmentIds(fragmentIds)
              .prefilter(true)
              .nearest(
                  new Query.Builder()
                      .setColumn(TestVectorDataset.vectorColumnName)
                      .setKey(key)
                      .setK(6)
                      .setUseIndex(true)
                      .build())
              .build();
      try (Dataset dataset = testVectorDataset.appendNewData()) {
        try (Scanner scanner = dataset.newScan(options)) {
          try (ArrowReader reader = scanner.scanBatches()) {
            VectorSchemaRoot root = reader.getVectorSchemaRoot();
            System.out.println("Schema:");
            assertTrue(reader.loadNextBatch(), "Expected at least one batch");

            assertEquals(6, root.getRowCount(), "Expected 6 results");

            assertEquals(4, root.getSchema().getFields().size(), "Expected 4 columns");
            assertEquals("i", root.getSchema().getFields().get(0).getName());
            assertEquals("s", root.getSchema().getFields().get(1).getName());
            assertEquals(
                TestVectorDataset.vectorColumnName, root.getSchema().getFields().get(2).getName());
            assertEquals("_distance", root.getSchema().getFields().get(3).getName());

            IntVector iVector = (IntVector) root.getVector("i");
            Set<Integer> expectedI = new HashSet<>(Arrays.asList(240, 320, 241, 321, 242, 322));
            Set<Integer> actualI = new HashSet<>();
            for (int i = 0; i < iVector.getValueCount(); i++) {
              actualI.add(iVector.get(i));
            }
            assertEquals(expectedI, actualI, "Unexpected values in 'i' column");

            Float4Vector distanceVector = (Float4Vector) root.getVector("_distance");
            float prevDistance = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < distanceVector.getValueCount(); i++) {
              float distance = distanceVector.get(i);
              assertTrue(distance >= prevDistance, "Distances should be in ascending order");
              prevDistance = distance;
            }

            assertFalse(reader.loadNextBatch(), "Expected only one batch");
          }
        }
      }
    }
  }

  @Test
  void test_vector_index_name() throws Exception {
    try (TestVectorDataset fixture =
            new TestVectorDataset(tempDir.resolve("test_vector_index_name"));
        Dataset dataset = fixture.create()) {
      VectorIndexParams l2FlatParams =
          new VectorIndexParams.Builder(new IvfBuildParams.Builder().setNumPartitions(2).build())
              .setDistanceType(DistanceType.L2)
              .build();
      VectorIndexParams l2SqParams =
          new VectorIndexParams.Builder(new IvfBuildParams.Builder().setNumPartitions(2).build())
              .setDistanceType(DistanceType.L2)
              .setSqParams(new SQBuildParams.Builder().build())
              .build();
      VectorIndexParams cosParams =
          new VectorIndexParams.Builder(new IvfBuildParams.Builder().setNumPartitions(2).build())
              .setDistanceType(DistanceType.Cosine)
              .build();
      dataset.createIndex(
          Collections.singletonList(TestVectorDataset.vectorColumnName),
          IndexType.VECTOR,
          Optional.of("idx_l2_flat"),
          IndexParams.builder().setVectorIndexParams(l2FlatParams).build(),
          false);
      dataset.createIndex(
          Collections.singletonList(TestVectorDataset.vectorColumnName),
          IndexType.VECTOR,
          Optional.of("idx_l2_sq"),
          IndexParams.builder().setVectorIndexParams(l2SqParams).build(),
          false);
      dataset.createIndex(
          Collections.singletonList(TestVectorDataset.vectorColumnName),
          IndexType.VECTOR,
          Optional.of("idx_cos"),
          IndexParams.builder().setVectorIndexParams(cosParams).build(),
          false);
      dataset.createIndex(
          Collections.singletonList("i"),
          IndexType.BTREE,
          Optional.of("i_btree"),
          IndexParams.builder().setScalarIndexParams(ScalarIndexParams.create("btree")).build(),
          false);

      float[] key = new float[32];
      Arrays.fill(key, 1000.0f);

      // Selecting idx_cos yields Cosine distances (<= 2.0) on both sync and async scanners.
      Query cosQuery =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(key)
              .setK(5)
              .setNprobes(2)
              .setIndexName("idx_cos")
              .build();
      assertEquals(Optional.of("idx_cos"), cosQuery.getIndexName());
      ScanOptions cosOptions = new ScanOptions.Builder().nearest(cosQuery).build();
      try (LanceScanner scanner = dataset.newScan(cosOptions);
          ArrowReader reader = scanner.scanBatches()) {
        assertTrue(reader.loadNextBatch());
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        assertEquals(5, root.getRowCount());
        Float4Vector distances = (Float4Vector) root.getVector("_distance");
        assertTrue(distances.get(0) <= 2.0f, "Expected Cosine distance, got " + distances.get(0));
      }
      try (BufferAllocator allocator = new RootAllocator();
          AsyncScanner scanner = AsyncScanner.create(dataset, cosOptions, allocator);
          ArrowReader reader = scanner.scanBatchesAsync().get(10, TimeUnit.SECONDS)) {
        assertTrue(reader.loadNextBatch());
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        assertEquals(5, root.getRowCount());
        Float4Vector distances = (Float4Vector) root.getVector("_distance");
        assertTrue(distances.get(0) <= 2.0f, "Expected Cosine distance, got " + distances.get(0));
      }

      // Same-metric disambiguation: quantized refinement succeeds on idx_l2_sq and fails on
      // idx_l2_flat.
      Query sqQuery =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(key)
              .setK(5)
              .setNprobes(2)
              .setQuantizedRefineFactor(2)
              .setIndexName("idx_l2_sq")
              .build();
      try (LanceScanner scanner =
              dataset.newScan(new ScanOptions.Builder().nearest(sqQuery).build());
          ArrowReader reader = scanner.scanBatches()) {
        assertTrue(reader.loadNextBatch());
        assertEquals(5, reader.getVectorSchemaRoot().getRowCount());
      }

      Query flatQuantizedQuery =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(key)
              .setK(5)
              .setNprobes(2)
              .setQuantizedRefineFactor(2)
              .setIndexName("idx_l2_flat")
              .build();
      assertThrows(
          UnsupportedOperationException.class,
          () -> {
            try (LanceScanner scanner =
                    dataset.newScan(new ScanOptions.Builder().nearest(flatQuantizedQuery).build());
                ArrowReader reader = scanner.scanBatches()) {
              reader.loadNextBatch();
            }
          });

      // Clearing indexName with null restores implicit selection (idx_l2_flat, L2 distance > 2.0).
      Query defaultQuery =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(key)
              .setK(5)
              .setNprobes(2)
              .setIndexName("idx_cos")
              .setIndexName(null)
              .build();
      assertEquals(Optional.empty(), defaultQuery.getIndexName());
      try (LanceScanner scanner =
              dataset.newScan(new ScanOptions.Builder().nearest(defaultQuery).build());
          ArrowReader reader = scanner.scanBatches()) {
        assertTrue(reader.loadNextBatch());
        Float4Vector distances = (Float4Vector) reader.getVectorSchemaRoot().getVector("_distance");
        assertTrue(distances.get(0) > 2.0f, "Expected L2 distance, got " + distances.get(0));
      }

      // Matching indexSegments succeeds; mismatched indexSegments is rejected.
      Map<String, UUID> segmentByName =
          dataset.describeIndices().stream()
              .collect(
                  Collectors.toMap(
                      IndexDescription::getName, desc -> desc.getSegments().get(0).uuid()));
      ScanOptions matchingSegments =
          new ScanOptions.Builder()
              .nearest(sqQuery)
              .indexSegments(Collections.singletonList(segmentByName.get("idx_l2_sq")))
              .build();
      try (LanceScanner scanner = dataset.newScan(matchingSegments);
          ArrowReader reader = scanner.scanBatches()) {
        assertTrue(reader.loadNextBatch());
        assertEquals(5, reader.getVectorSchemaRoot().getRowCount());
      }
      ScanOptions mismatchedSegments =
          new ScanOptions.Builder()
              .nearest(sqQuery)
              .indexSegments(Collections.singletonList(segmentByName.get("idx_l2_flat")))
              .build();
      IllegalArgumentException segErr =
          assertThrows(
              IllegalArgumentException.class,
              () -> {
                try (LanceScanner scanner = dataset.newScan(mismatchedSegments);
                    ArrowReader reader = scanner.scanBatches()) {
                  reader.loadNextBatch();
                }
              });
      assertTrue(
          segErr.getMessage().contains("idx_l2_flat") && segErr.getMessage().contains("idx_l2_sq"),
          segErr.getMessage());

      // Empty name, missing index, non-vector index, metric mismatch, and useIndex=false fail.
      Query emptyNameQuery =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(key)
              .setK(5)
              .setIndexName("")
              .build();
      IllegalArgumentException emptyErr =
          assertThrows(
              IllegalArgumentException.class,
              () -> {
                try (LanceScanner scanner =
                        dataset.newScan(new ScanOptions.Builder().nearest(emptyNameQuery).build());
                    ArrowReader reader = scanner.scanBatches()) {
                  reader.loadNextBatch();
                }
              });
      assertTrue(emptyErr.getMessage().contains("empty"), emptyErr.getMessage());

      Query missingQuery =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(key)
              .setK(5)
              .setIndexName("missing_idx")
              .build();
      IllegalArgumentException missingErr =
          assertThrows(
              IllegalArgumentException.class,
              () -> {
                try (LanceScanner scanner =
                        dataset.newScan(new ScanOptions.Builder().nearest(missingQuery).build());
                    ArrowReader reader = scanner.scanBatches()) {
                  reader.loadNextBatch();
                }
              });
      assertTrue(missingErr.getMessage().contains("missing_idx"), missingErr.getMessage());

      Query nonVectorQuery =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(key)
              .setK(5)
              .setIndexName("i_btree")
              .build();
      IllegalArgumentException nonVectorErr =
          assertThrows(
              IllegalArgumentException.class,
              () -> {
                try (LanceScanner scanner =
                        dataset.newScan(new ScanOptions.Builder().nearest(nonVectorQuery).build());
                    ArrowReader reader = scanner.scanBatches()) {
                  reader.loadNextBatch();
                }
              });
      assertTrue(
          nonVectorErr.getMessage().contains("not a vector index"), nonVectorErr.getMessage());

      Query metricMismatch =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(key)
              .setK(5)
              .setDistanceType(DistanceType.L2)
              .setIndexName("idx_cos")
              .build();
      IllegalArgumentException mismatchErr =
          assertThrows(
              IllegalArgumentException.class,
              () -> {
                try (LanceScanner scanner =
                        dataset.newScan(new ScanOptions.Builder().nearest(metricMismatch).build());
                    ArrowReader reader = scanner.scanBatches()) {
                  reader.loadNextBatch();
                }
              });
      assertTrue(mismatchErr.getMessage().contains("Cosine"), mismatchErr.getMessage());

      Query useIndexFalse =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(key)
              .setK(5)
              .setUseIndex(false)
              .setIndexName("idx_cos")
              .build();
      IllegalArgumentException useIndexErr =
          assertThrows(
              IllegalArgumentException.class,
              () -> {
                try (LanceScanner scanner =
                        dataset.newScan(new ScanOptions.Builder().nearest(useIndexFalse).build());
                    ArrowReader reader = scanner.scanBatches()) {
                  reader.loadNextBatch();
                }
              });
      assertTrue(useIndexErr.getMessage().contains("use_index=false"), useIndexErr.getMessage());
    }
  }

  private static class TestCase {
    final Optional<String> filter;
    final Optional<Integer> limit;
    final boolean useIndex;

    TestCase(Optional<String> filter, Optional<Integer> limit, boolean useIndex) {
      this.filter = filter;
      this.limit = limit;
      this.useIndex = useIndex;
    }
  }
}
