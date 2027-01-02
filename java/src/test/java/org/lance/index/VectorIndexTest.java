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
package org.lance.index;

import org.lance.Dataset;
import org.lance.Fragment;
import org.lance.FragmentOperation;
import org.lance.TestVectorDataset;
import org.lance.index.vector.HnswBuildParams;
import org.lance.index.vector.IvfBuildParams;
import org.lance.index.vector.IvfPartitionAssignments;
import org.lance.index.vector.PQBuildParams;
import org.lance.index.vector.RQBuildParams;
import org.lance.index.vector.RQModel;
import org.lance.index.vector.RQRotationType;
import org.lance.index.vector.RefinedVectorCandidate;
import org.lance.index.vector.SQBuildParams;
import org.lance.index.vector.SQModel;
import org.lance.index.vector.VectorIndexCandidates;
import org.lance.index.vector.VectorIndexParams;
import org.lance.index.vector.VectorTrainer;
import org.lance.ipc.AsyncScanner;
import org.lance.ipc.LanceScanner;
import org.lance.ipc.Query;
import org.lance.ipc.ScanOptions;

import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.Float4Vector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.TinyIntVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.complex.FixedSizeListVector;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class VectorIndexTest {

  @Test
  public void testUnorderedAsyncVectorSearch(@TempDir Path tempDir) throws Exception {
    // Each fragment contains 80 two-dimensional vectors. Row i is [2i, 2i + 1].
    try (TestVectorDataset fixture = new TestVectorDataset(tempDir.resolve("unordered"), 160, 2);
        Dataset dataset = fixture.create(true);
        RootAllocator allocator = new RootAllocator()) {
      String column = TestVectorDataset.vectorColumnName;
      IndexParams params =
          IndexParams.builder()
              .setVectorIndexParams(VectorIndexParams.ivfFlat(2, DistanceType.L2))
              .build();
      dataset.createIndex(
          IndexOptions.builder(List.of(column), IndexType.IVF_FLAT, params).build());
      Query query =
          new Query.Builder()
              .setColumn(column)
              .setKey(new float[] {0, 1})
              .setK(3)
              .setNprobes(2)
              .build();
      ScanOptions options =
          new ScanOptions.Builder()
              .nearest(query)
              .columns(List.of("i", "_distance"))
              .orderedResults(false)
              .build();
      try (AsyncScanner scanner = AsyncScanner.create(dataset, options, allocator);
          ArrowReader reader = scanner.scanBatchesAsync().get(10, TimeUnit.SECONDS)) {
        List<Map.Entry<Integer, Float>> hits = new ArrayList<>();
        while (reader.loadNextBatch()) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          IntVector ids = (IntVector) root.getVector("i");
          Float4Vector distances = (Float4Vector) root.getVector("_distance");
          for (int i = 0; i < root.getRowCount(); i++) {
            hits.add(Map.entry(ids.get(i), distances.get(i)));
          }
        }
        hits.sort(Map.Entry.comparingByKey());
        assertEquals(List.of(Map.entry(0, 0f), Map.entry(1, 8f), Map.entry(2, 32f)), hits);
      }
    }
  }

  @Test
  public void testSearchVectorIndexPartitionsByQuery(@TempDir Path tempDir) throws Exception {
    try (TestVectorDataset fixture = new TestVectorDataset(tempDir.resolve("partitions"), 0, 2);
        Dataset dataset = fixture.create(true)) {
      String column = TestVectorDataset.vectorColumnName;
      IndexParams params =
          IndexParams.builder()
              .setVectorIndexParams(VectorIndexParams.ivfFlat(2, DistanceType.L2))
              .build();
      Index index =
          dataset.createIndex(
              IndexOptions.builder(List.of(column), IndexType.IVF_FLAT, params).build());
      long version = dataset.version();
      float[][] queries = {{0, 1}, {2, 3}, {4, 5}};
      IvfPartitionAssignments plan =
          dataset.planVectorIndexPartitions(column, index.uuid(), queries, 2);
      assertEquals(version, plan.getVersion());
      assertEquals(index.uuid(), plan.getSegmentId());
      assertEquals(queries.length, plan.getPartitionIds().length);
      assertEquals(queries.length, plan.getCentroidDistances().length);
      for (int query = 0; query < queries.length; query++) {
        assertEquals(2, plan.getPartitionIds()[query].length);
        assertEquals(2, plan.getCentroidDistances()[query].length);
      }
      assertEquals(
          1,
          dataset.planVectorIndexPartitions(column, index.uuid(), queries, 1)
              .getPartitionIds()[0]
              .length);

      VectorIndexCandidates all = dataset.searchVectorIndexPartitions(column, queries, plan, 1);
      assertArrayEquals(new long[] {1}, all.getRowIds()[1]);
      assertArrayEquals(new float[] {0.0f}, all.getDistances()[1]);

      int[][] partitions = {plan.getPartitionIds()[0], {}, plan.getPartitionIds()[2]};
      float[][] distances = {plan.getCentroidDistances()[0], {}, plan.getCentroidDistances()[2]};
      IvfPartitionAssignments assignments =
          new IvfPartitionAssignments(version, index.uuid(), partitions, distances);

      VectorIndexCandidates candidates =
          dataset.searchVectorIndexPartitions(column, queries, assignments, 1);
      assertEquals(DistanceType.L2, candidates.getMetric());
      assertEquals(1.0f, candidates.getDistanceScale());
      assertEquals(3, candidates.getRowIds().length);
      assertEquals(3, candidates.getDistances().length);
      assertArrayEquals(new long[] {0}, candidates.getRowIds()[0]);
      assertArrayEquals(new long[0], candidates.getRowIds()[1]);
      assertArrayEquals(new long[] {2}, candidates.getRowIds()[2]);
      assertArrayEquals(new float[] {0.0f}, candidates.getDistances()[0]);
      assertArrayEquals(new float[0], candidates.getDistances()[1]);
      assertArrayEquals(new float[] {0.0f}, candidates.getDistances()[2]);

      IllegalArgumentException staleSnapshot =
          assertThrows(
              IllegalArgumentException.class,
              () ->
                  dataset.searchVectorIndexPartitions(
                      column,
                      queries,
                      new IvfPartitionAssignments(version - 1, index.uuid(), partitions, distances),
                      1));
      assertTrue(staleSnapshot.getMessage().contains("assignments target snapshot"));

      IllegalArgumentException invalidDistances =
          assertThrows(
              IllegalArgumentException.class,
              () ->
                  dataset.searchVectorIndexPartitions(
                      column,
                      queries,
                      new IvfPartitionAssignments(
                          version, index.uuid(), partitions, new float[][] {{1}, {}, {3, 4}}),
                      1));
      assertTrue(invalidDistances.getMessage().contains("equal lengths for query 0"));
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  public void testRefineVectorCandidatesAcrossFragments(boolean stableRowIds, @TempDir Path tempDir)
      throws Exception {
    try (TestVectorDataset fixture = new TestVectorDataset(tempDir.resolve("refine"), 0, 2);
        Dataset dataset = fixture.create(stableRowIds)) {
      assertEquals(stableRowIds, dataset.hasStableRowIds());
      List<Fragment> fragments = dataset.getFragments();
      long first = stableRowIds ? 0 : ((long) fragments.get(0).getId()) << 32;
      long second = stableRowIds ? 80 : ((long) fragments.get(1).getId()) << 32;
      long deleted = stableRowIds ? 160 : ((long) fragments.get(2).getId()) << 32;
      dataset.delete("i = 160");
      String column = TestVectorDataset.vectorColumnName;

      RefinedVectorCandidate[][] refined =
          dataset.refineVectorCandidates(
              column,
              DistanceType.L2,
              new float[][] {{0, 1}, {2, 3}, {4, 5}, {0, 1}},
              new long[][] {
                {second, first + 1, first, first},
                {first, first + 1},
                {},
                stableRowIds ? new long[] {deleted, Long.MAX_VALUE} : new long[] {deleted}
              },
              2);

      assertEquals(4, refined.length);
      assertEquals(2, refined[0].length);
      assertEquals(first, refined[0][0].getRowId());
      assertEquals(second, refined[0][1].getRowId());
      assertEquals(0.0f, refined[0][0].getDistance());
      assertEquals(0.0f, refined[0][1].getDistance());
      assertEquals(2, refined[1].length);
      assertEquals(first + 1, refined[1][0].getRowId());
      assertEquals(first, refined[1][1].getRowId());
      assertEquals(0.0f, refined[1][0].getDistance());
      assertEquals(8.0f, refined[1][1].getDistance());
      assertEquals(0, refined[2].length);
      assertEquals(0, refined[3].length);
    }
  }

  @Test
  public void testRefineVectorCandidatesRejectsMismatchedVectorWidth(@TempDir Path tempDir)
      throws Exception {
    try (TestVectorDataset fixture = new TestVectorDataset(tempDir.resolve("refine"), 0, 2);
        Dataset dataset = fixture.create()) {
      assertThrows(
          IllegalArgumentException.class,
          () ->
              dataset.refineVectorCandidates(
                  TestVectorDataset.vectorColumnName,
                  DistanceType.L2,
                  new float[][] {{0, 1, 2, 3}},
                  new long[][] {{0}},
                  1));
    }
  }

  @ParameterizedTest
  @EnumSource(
      value = IndexType.class,
      names = {"IVF_FLAT", "IVF_PQ"})
  @SuppressWarnings("deprecation")
  public void testCreateIndexWithConcreteVectorType(IndexType indexType, @TempDir Path tempDir)
      throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve(indexType.name()))) {
      try (Dataset dataset = testVectorDataset.create()) {
        VectorIndexParams vectorIndexParams =
            indexType == IndexType.IVF_FLAT
                ? VectorIndexParams.ivfFlat(2, DistanceType.L2)
                : VectorIndexParams.ivfPq(2, 8, 2, DistanceType.L2, 2);
        IndexParams indexParams =
            IndexParams.builder().setVectorIndexParams(vectorIndexParams).build();

        Index index =
            dataset.createIndex(
                Collections.singletonList(TestVectorDataset.vectorColumnName),
                indexType,
                Optional.empty(),
                indexParams,
                false);

        assertNotNull(index);
        assertTrue(dataset.listIndexes().contains(index.name()));
      }
    }
  }

  @Test
  public void testCreateIvfFlatIndexPropagatesProgressFailure(@TempDir Path tempDir)
      throws Exception {
    String indexName = "ivf_progress_failure_idx";
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("ivf_progress_failure"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        long initialVersion = dataset.version();
        IndexParams indexParams =
            IndexParams.builder()
                .setVectorIndexParams(VectorIndexParams.ivfFlat(2, DistanceType.L2))
                .build();
        IndexOptions options =
            IndexOptions.builder(
                    Collections.singletonList(TestVectorDataset.vectorColumnName),
                    IndexType.IVF_FLAT,
                    indexParams)
                .withIndexName(indexName)
                .build();
        IndexBuildProgress progress =
            new IndexBuildProgress() {
              @Override
              public void stageStart(String stage, Optional<Long> total, String unit) {}

              @Override
              public void stageProgress(String stage, long completed) {
                if (stage.equals("train_ivf")) {
                  throw new IllegalStateException("vector progress callback failure");
                }
              }

              @Override
              public void stageComplete(String stage) {}
            };

        RuntimeException failure =
            assertThrows(RuntimeException.class, () -> dataset.createIndex(options, progress));

        assertFalse(
            failure instanceof IllegalArgumentException,
            "Progress callback failures should not be reported as invalid input: " + failure);
        assertTrue(
            causeChainContains(failure, "stageProgress")
                && causeChainContains(failure, "train_ivf")
                && causeChainContains(failure, "java.lang.IllegalStateException")
                && causeChainContains(failure, "vector progress callback failure"),
            "Expected callback context and original Java exception details, got: " + failure);
        assertEquals(initialVersion, dataset.version(), "Failed index build must not commit");
        assertFalse(
            dataset.listIndexes().contains(indexName), "Failed index build must not publish index");
      }
    }
  }

  @ParameterizedTest
  @CsvSource({"false, 0.0", "false, 1.0", "true, 0.0", "true, 1.0"})
  public void testCreateIvfFlatIndexDistributively(
      boolean async, double effort, @TempDir Path tempDir) throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("merge_ivfflat_index_metadata"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        List<Fragment> fragments = dataset.getFragments();
        assertTrue(
            fragments.size() >= 2,
            "Expected dataset to have at least two fragments for distributed indexing");

        int numPartitions = 2;

        IvfBuildParams ivfTrainParams =
            new IvfBuildParams.Builder().setNumPartitions(numPartitions).setMaxIters(1).build();

        float[] centroids =
            VectorTrainer.trainIvfCentroids(
                dataset, TestVectorDataset.vectorColumnName, ivfTrainParams);

        IvfBuildParams ivfParams =
            new IvfBuildParams.Builder()
                .setNumPartitions(numPartitions)
                .setMaxIters(1)
                .setCentroids(centroids)
                .build();

        VectorIndexParams vectorIndexParams =
            new VectorIndexParams.Builder(ivfParams).setDistanceType(DistanceType.L2).build();

        IndexParams indexParams =
            IndexParams.builder().setVectorIndexParams(vectorIndexParams).build();

        Index firstSegment =
            dataset.createIndex(
                IndexOptions.builder(
                        Collections.singletonList(TestVectorDataset.vectorColumnName),
                        IndexType.IVF_FLAT,
                        indexParams)
                    .withIndexName(TestVectorDataset.indexName)
                    .withFragmentIds(Collections.singletonList(fragments.get(0).getId()))
                    .build());

        Index secondSegment =
            dataset.createIndex(
                IndexOptions.builder(
                        Collections.singletonList(TestVectorDataset.vectorColumnName),
                        IndexType.IVF_FLAT,
                        indexParams)
                    .withIndexName(TestVectorDataset.indexName)
                    .withFragmentIds(Collections.singletonList(fragments.get(1).getId()))
                    .build());

        // The index should not be visible before metadata merge & commit
        assertFalse(
            dataset.listIndexes().contains(TestVectorDataset.indexName),
            "Partially created IVF_FLAT index should not present before commit");

        List<Index> committed =
            dataset.commitExistingIndexSegments(
                TestVectorDataset.indexName,
                TestVectorDataset.vectorColumnName,
                List.of(firstSegment, secondSegment));
        assertEquals(2, committed.size());
        assertTrue(dataset.listIndexes().contains(TestVectorDataset.indexName));

        float[] key = new float[32];
        for (int i = 0; i < key.length; i++) {
          key[i] = 32 + i;
        }
        Query query =
            new Query.Builder()
                .setColumn(TestVectorDataset.vectorColumnName)
                .setKey(key)
                .setK(5)
                .setSearchEffort(effort)
                .setNprobes(1)
                .build();
        // Each fragment repeats the vectors but has distinct row IDs. Selecting a segment
        // must exclude equally close rows in the other segments and unindexed fragments.
        for (int segment = 0; segment < 2; segment++) {
          ScanOptions options =
              new ScanOptions.Builder()
                  .nearest(query)
                  .collectStats(!async)
                  .indexSegments(List.of(segment == 0 ? firstSegment.uuid() : secondSegment.uuid()))
                  .build();
          try (RootAllocator allocator = new RootAllocator();
              AutoCloseable scanner =
                  async
                      ? AsyncScanner.create(dataset, options, allocator)
                      : dataset.newScan(options)) {
            Set<Integer> actual = new HashSet<>();
            try (ArrowReader reader =
                async
                    ? ((AsyncScanner) scanner).scanBatchesAsync().get(10, TimeUnit.SECONDS)
                    : ((LanceScanner) scanner).scanBatches()) {
              while (reader.loadNextBatch()) {
                IntVector ids = (IntVector) reader.getVectorSchemaRoot().getVector("i");
                for (int row = 0; row < ids.getValueCount(); row++) {
                  actual.add(ids.get(row));
                }
              }
            }
            if (!async) {
              assertEquals(
                  effort == 0 ? 1L : 2L,
                  ((LanceScanner) scanner)
                      .getStats()
                      .orElseThrow()
                      .getAllCounts()
                      .get("partitions_searched")
                      .longValue());
            }
            int base = segment * 80;
            assertEquals(Set.of(base, base + 1, base + 2, base + 3, base + 4), actual);
          }
        }

        List<ScanOptions> invalidOptions =
            List.of(
                new ScanOptions.Builder().nearest(query).indexSegments(List.of()).build(),
                new ScanOptions.Builder().indexSegments(List.of(firstSegment.uuid())).build(),
                new ScanOptions.Builder()
                    .nearest(query)
                    .indexSegments(List.of(UUID.randomUUID()))
                    .build(),
                new ScanOptions.Builder()
                    .nearest(
                        new Query.Builder()
                            .setColumn(TestVectorDataset.vectorColumnName)
                            .setKey(key)
                            .setSearchEffort(Double.NaN)
                            .build())
                    .build());
        List<String> errors =
            List.of(
                "empty segment list",
                "only supported for vector search",
                "unknown index segments",
                "search_effort");
        for (int i = 0; i < invalidOptions.size(); i++) {
          ScanOptions options = invalidOptions.get(i);
          Exception failure =
              assertThrows(
                  Exception.class,
                  () -> {
                    try (RootAllocator allocator = new RootAllocator();
                        AutoCloseable scanner =
                            async
                                ? AsyncScanner.create(dataset, options, allocator)
                                : dataset.newScan(options);
                        ArrowReader reader =
                            async
                                ? ((AsyncScanner) scanner)
                                    .scanBatchesAsync()
                                    .get(10, TimeUnit.SECONDS)
                                : ((LanceScanner) scanner).scanBatches()) {
                      reader.loadNextBatch();
                    }
                  });
          assertTrue(causeChainContains(failure, errors.get(i)), failure.toString());
        }
      }
    }
  }

  @Test
  public void testCreateIvfPqIndexDistributively(@TempDir Path tempDir) throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("merge_ivfpq_index_metadata"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        List<Fragment> fragments = dataset.getFragments();
        assertTrue(
            fragments.size() >= 2,
            "Expected dataset to have at least two fragments for distributed indexing");

        int numPartitions = 2;
        int numSubVectors = 2;
        int numBits = 8;

        IvfBuildParams ivfTrainParams =
            new IvfBuildParams.Builder().setNumPartitions(numPartitions).setMaxIters(1).build();

        PQBuildParams pqTrainParams =
            new PQBuildParams.Builder()
                .setNumSubVectors(numSubVectors)
                .setNumBits(numBits)
                .setMaxIters(2)
                .setSampleRate(256)
                .build();

        float[] centroids =
            VectorTrainer.trainIvfCentroids(
                dataset, TestVectorDataset.vectorColumnName, ivfTrainParams);

        float[] codebook =
            VectorTrainer.trainPqCodebook(
                dataset,
                TestVectorDataset.vectorColumnName,
                pqTrainParams,
                DistanceType.L2,
                centroids);

        IvfBuildParams ivfParams =
            new IvfBuildParams.Builder()
                .setNumPartitions(numPartitions)
                .setMaxIters(1)
                .setCentroids(centroids)
                .build();

        PQBuildParams pqParams =
            new PQBuildParams.Builder()
                .setNumSubVectors(numSubVectors)
                .setNumBits(numBits)
                .setMaxIters(2)
                .setSampleRate(256)
                .setCodebook(codebook)
                .build();

        VectorIndexParams vectorIndexParams =
            VectorIndexParams.withIvfPqParams(DistanceType.L2, ivfParams, pqParams);

        IndexParams indexParams =
            IndexParams.builder().setVectorIndexParams(vectorIndexParams).build();

        Index firstSegment =
            dataset.createIndex(
                IndexOptions.builder(
                        Collections.singletonList(TestVectorDataset.vectorColumnName),
                        IndexType.IVF_PQ,
                        indexParams)
                    .withIndexName(TestVectorDataset.indexName)
                    .withFragmentIds(Collections.singletonList(fragments.get(0).getId()))
                    .build());

        Index secondSegment =
            dataset.createIndex(
                IndexOptions.builder(
                        Collections.singletonList(TestVectorDataset.vectorColumnName),
                        IndexType.IVF_PQ,
                        indexParams)
                    .withIndexName(TestVectorDataset.indexName)
                    .withFragmentIds(Collections.singletonList(fragments.get(1).getId()))
                    .build());

        assertFalse(
            dataset.listIndexes().contains(TestVectorDataset.indexName),
            "Partially created IVF_PQ index should not present before commit");

        List<Index> committed =
            dataset.commitExistingIndexSegments(
                TestVectorDataset.indexName,
                TestVectorDataset.vectorColumnName,
                List.of(firstSegment, secondSegment));
        assertEquals(2, committed.size());
        assertTrue(dataset.listIndexes().contains(TestVectorDataset.indexName));
      }
    }
  }

  @ParameterizedTest
  @CsvSource({"IVF_SQ,L2,", "IVF_SQ,L2,L2", "IVF_HNSW_SQ,Cosine,Cosine", "IVF_SQ,Dot,L2"})
  public void testCreateIvfSqIndexDistributively(
      IndexType indexType, DistanceType metric, DistanceType modelMetric, @TempDir Path tempDir)
      throws Exception {
    // Different fragments have different bounds when trained independently.
    try (TestVectorDataset fixture = new TestVectorDataset(tempDir.resolve("distributed_sq"), 32);
        Dataset dataset = fixture.create()) {
      String column = TestVectorDataset.vectorColumnName;
      List<Fragment> fragments = dataset.getFragments();
      IvfBuildParams training =
          new IvfBuildParams.Builder().setNumPartitions(2).setMaxIters(1).build();
      IvfBuildParams ivf =
          new IvfBuildParams.Builder()
              .setNumPartitions(2)
              .setCentroids(VectorTrainer.trainIvfCentroids(dataset, column, training, metric))
              .build();
      SQBuildParams.Builder sq = new SQBuildParams.Builder();
      if (modelMetric != null) {
        SQModel model = VectorTrainer.trainSqModel(dataset, column, sq.build(), modelMetric);
        sq.setModel(SQModel.fromBytes(model.toBytes()));
      }
      VectorIndexParams.Builder vector =
          new VectorIndexParams.Builder(ivf).setDistanceType(metric).setSqParams(sq.build());
      if (indexType == IndexType.IVF_HNSW_SQ) {
        vector.setHnswParams(new HnswBuildParams.Builder().build());
      }
      IndexParams params = IndexParams.builder().setVectorIndexParams(vector.build()).build();
      List<Index> segments = new ArrayList<>();
      for (Fragment fragment : fragments.subList(0, 2)) {
        segments.add(
            dataset.createIndex(
                IndexOptions.builder(List.of(column), indexType, params)
                    .withIndexName(TestVectorDataset.indexName)
                    .withFragmentIds(List.of(fragment.getId()))
                    .build()));
      }
      assertFalse(dataset.listIndexes().contains(TestVectorDataset.indexName));
      assertEquals(
          2,
          dataset
              .commitExistingIndexSegments(TestVectorDataset.indexName, column, segments)
              .size());
      assertTrue(dataset.listIndexes().contains(TestVectorDataset.indexName));
      if (modelMetric == null) {
        return;
      }

      float[] key = new float[32];
      for (int i = 0; i < key.length; i++) {
        key[i] = 32 + i;
      }
      Query query =
          new Query.Builder()
              .setColumn(column)
              .setKey(key)
              .setDistanceType(metric)
              .setK(2)
              .setNprobes(2)
              .build();
      assertSharedSqRecall(
          dataset, query, List.of(segments.get(0).uuid(), segments.get(1).uuid()), metric);
      Index merged = dataset.mergeExistingIndexSegments(segments);
      assertEquals(
          Set.of(fragments.get(0).getId(), fragments.get(1).getId()),
          new HashSet<>(merged.fragments().orElseThrow()));
      assertEquals(
          1,
          dataset
              .commitExistingIndexSegments(TestVectorDataset.indexName, column, List.of(merged))
              .size());
      assertSharedSqRecall(dataset, query, List.of(merged.uuid()), metric);
    }
  }

  private static void assertSharedSqRecall(
      Dataset dataset, Query query, List<UUID> segments, DistanceType metric) throws Exception {
    ScanOptions options =
        new ScanOptions.Builder().nearest(query).indexSegments(segments).fastSearch(true).build();
    List<Integer> actual = new ArrayList<>();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        IntVector ids = (IntVector) reader.getVectorSchemaRoot().getVector("i");
        for (int row = 0; row < ids.getValueCount(); row++) {
          actual.add(ids.get(row));
        }
      }
    }
    assertEquals(2, actual.size());
    Set<Integer> distinct = Set.copyOf(actual);
    assertEquals(2, distinct.size());
    if (metric == DistanceType.Dot) {
      // 79 and 158 have identical vectors and tie for second behind 159.
      assertEquals(159, actual.get(0));
      assertTrue(Set.of(79, 158).contains(actual.get(1)), actual.toString());
    } else if (metric == DistanceType.L2) {
      assertEquals(Set.of(1, 80), distinct);
    } else {
      assertTrue(actual.contains(1) || actual.contains(80), actual.toString());
    }
  }

  @ParameterizedTest
  @EnumSource(
      value = IndexType.class,
      names = {"IVF_RQ", "IVF_HNSW_RQ", "IVF_HNSW_FLAT"})
  public void testCreateIvfRqAndHnswFlatIndex(IndexType indexType, @TempDir Path tempDir)
      throws Exception {
    Path datasetPath = tempDir.resolve(indexType.name().toLowerCase());

    try (TestVectorDataset testVectorDataset = new TestVectorDataset(datasetPath)) {
      try (Dataset dataset = testVectorDataset.create()) {
        IvfBuildParams ivf = new IvfBuildParams.Builder().setNumPartitions(2).build();
        RQBuildParams rq =
            new RQBuildParams.Builder()
                .setNumBits((byte) 1)
                .setRotationType(RQRotationType.MATRIX)
                .build();

        HnswBuildParams hnsw = new HnswBuildParams.Builder().build();
        VectorIndexParams vectorIndexParams =
            indexType == IndexType.IVF_HNSW_FLAT
                ? VectorIndexParams.withIvfHnswFlatParams(DistanceType.L2, ivf, hnsw)
                : indexType == IndexType.IVF_HNSW_RQ
                    ? VectorIndexParams.withIvfHnswRqParams(DistanceType.L2, ivf, hnsw, rq)
                    : VectorIndexParams.withIvfRqParams(DistanceType.L2, ivf, rq);
        IndexParams indexParams =
            IndexParams.builder().setVectorIndexParams(vectorIndexParams).build();

        dataset.createIndex(
            IndexOptions.builder(
                    Collections.singletonList(TestVectorDataset.vectorColumnName),
                    indexType,
                    indexParams)
                .withIndexName(TestVectorDataset.indexName)
                .build());

        List<Index> indexes = dataset.getIndexes();
        Index rqIndex =
            indexes.stream()
                .filter(idx -> TestVectorDataset.indexName.equals(idx.name()))
                .findFirst()
                .orElse(null);

        assertNotNull(rqIndex, "Expected " + indexType + " index to be present");

        IndexType actualIndexType = rqIndex.indexType();
        assertNotNull(actualIndexType, "IndexType should be set for " + indexType + " index");

        // Today all vector indices share the same VectorIndexDetails type and map to VECTOR.
        // This assertion allows both VECTOR and the concrete type so it remains valid if the
        // mapping
        // is refined in the future.
        assertTrue(
            actualIndexType == IndexType.VECTOR || actualIndexType == indexType,
            "IndexType for "
                + indexType
                + " should be VECTOR or "
                + indexType
                + " but was "
                + actualIndexType);
        Map<String, Object> stats = dataset.getIndexStatistics(TestVectorDataset.indexName);
        assertEquals(indexType.name(), stats.get("index_type"));
        if (indexType != IndexType.IVF_HNSW_FLAT) {
          List<?> segments = (List<?>) stats.get("segments");
          Map<?, ?> segment = (Map<?, ?>) segments.get(0);
          assertEquals("matrix", ((Map<?, ?>) segment.get("sub_index")).get("rotation_type"));
        }

        float[] key = new float[32];
        for (int i = 0; i < key.length; i++) {
          key[i] = 32 + i;
        }
        Query query =
            new Query.Builder()
                .setColumn(TestVectorDataset.vectorColumnName)
                .setKey(key)
                .setK(2)
                .setNprobes(2)
                .build();
        try (LanceScanner scanner =
                dataset.newScan(new ScanOptions.Builder().nearest(query).build());
            ArrowReader reader = scanner.scanBatches()) {
          Set<Integer> actual = new HashSet<>();
          while (reader.loadNextBatch()) {
            IntVector ids = (IntVector) reader.getVectorSchemaRoot().getVector("i");
            for (int row = 0; row < ids.getValueCount(); row++) {
              actual.add(ids.get(row));
            }
          }
          assertEquals(2, actual.size());
          actual.retainAll(Set.of(1, 81, 161, 241, 321));
          assertTrue(
              actual.size() >= 1, "Expected Recall@2 >= 0.5 for " + indexType + ", got " + actual);
        }
      }
    }
  }

  @Test
  public void testIvfRqSharedModelEnablesPhysicalMerge(@TempDir Path tempDir) throws Exception {
    try (TestVectorDataset fixture = new TestVectorDataset(tempDir.resolve("ivf_rq_shared_model"));
        Dataset dataset = fixture.create()) {
      List<Fragment> fragments = dataset.getFragments();
      IvfBuildParams training =
          new IvfBuildParams.Builder().setNumPartitions(2).setMaxIters(1).build();
      float[] centroids =
          VectorTrainer.trainIvfCentroids(dataset, TestVectorDataset.vectorColumnName, training);
      IvfBuildParams ivf =
          new IvfBuildParams.Builder()
              .setNumPartitions(2)
              .setMaxIters(1)
              .setCentroids(centroids)
              .build();
      RQModel model = RQModel.fromBytes(RQModel.build(32, (byte) 1).toBytes());
      RQBuildParams rq = new RQBuildParams.Builder().setNumBits((byte) 1).setModel(model).build();
      IndexParams params =
          IndexParams.builder()
              .setVectorIndexParams(VectorIndexParams.withIvfRqParams(DistanceType.L2, ivf, rq))
              .build();

      Index first =
          dataset.createIndex(
              IndexOptions.builder(
                      List.of(TestVectorDataset.vectorColumnName), IndexType.IVF_RQ, params)
                  .withIndexName(TestVectorDataset.indexName)
                  .withFragmentIds(List.of(fragments.get(0).getId()))
                  .build());
      Index second =
          dataset.createIndex(
              IndexOptions.builder(
                      List.of(TestVectorDataset.vectorColumnName), IndexType.IVF_RQ, params)
                  .withIndexName(TestVectorDataset.indexName)
                  .withFragmentIds(List.of(fragments.get(1).getId()))
                  .build());
      Index merged = dataset.mergeExistingIndexSegments(List.of(first, second));
      assertEquals(
          Set.of(fragments.get(0).getId(), fragments.get(1).getId()),
          new HashSet<>(merged.fragments().orElseThrow()));
      Map<String, IndexFile> mergedFiles = new java.util.HashMap<>();
      for (IndexFile f : merged.getFiles().orElseThrow()) {
        mergedFiles.put(f.getPath(), f);
      }
      for (String expectedFile : List.of("index.idx", "auxiliary.idx")) {
        IndexFile f = mergedFiles.get(expectedFile);
        assertNotNull(f, "merged segment missing " + expectedFile);
        long metaSize = f.getFileMetadataSizeBytes().orElseThrow();
        assertTrue(metaSize > 0 && metaSize <= f.getSizeBytes());
      }
      assertEquals(
          1,
          dataset
              .commitExistingIndexSegments(
                  TestVectorDataset.indexName, TestVectorDataset.vectorColumnName, List.of(merged))
              .size());
      try (RootAllocator reopenAllocator = new RootAllocator();
          Dataset reopened = Dataset.open(dataset.uri(), reopenAllocator)) {
        Index committed =
            reopened.getIndexes().stream()
                .filter(idx -> TestVectorDataset.indexName.equals(idx.name()))
                .findFirst()
                .orElseThrow();
        Map<String, IndexFile> committedFiles = new java.util.HashMap<>();
        for (IndexFile f : committed.getFiles().orElseThrow()) {
          committedFiles.put(f.getPath(), f);
        }
        for (String expectedFile : List.of("index.idx", "auxiliary.idx")) {
          IndexFile f = committedFiles.get(expectedFile);
          assertNotNull(f, "committed segment missing " + expectedFile);
          assertEquals(
              mergedFiles.get(expectedFile).getFileMetadataSizeBytes(),
              f.getFileMetadataSizeBytes());
        }
      }

      float[] key = new float[32];
      for (int i = 0; i < key.length; i++) {
        key[i] = 32 + i;
      }
      Query query =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(key)
              .setK(2)
              .setNprobes(2)
              .build();
      ScanOptions options =
          new ScanOptions.Builder().nearest(query).indexSegments(List.of(merged.uuid())).build();
      try (LanceScanner scanner = dataset.newScan(options);
          ArrowReader reader = scanner.scanBatches()) {
        Set<Integer> actual = new HashSet<>();
        while (reader.loadNextBatch()) {
          IntVector ids = (IntVector) reader.getVectorSchemaRoot().getVector("i");
          for (int row = 0; row < ids.getValueCount(); row++) {
            actual.add(ids.get(row));
          }
        }
        assertEquals(2, actual.size());
        actual.retainAll(Set.of(1, 81));
        assertTrue(actual.size() >= 1, "Expected Recall@2 >= 0.5, got " + actual.size() / 2.0);
      }
    }
  }

  @Test
  public void testIvfRqModelDimensionMismatch(@TempDir Path tempDir) throws Exception {
    try (TestVectorDataset fixture = new TestVectorDataset(tempDir.resolve("ivf_rq_wrong_dim"));
        Dataset dataset = fixture.create()) {
      IvfBuildParams ivf = new IvfBuildParams.Builder().setNumPartitions(2).build();
      RQBuildParams rq =
          new RQBuildParams.Builder()
              .setNumBits((byte) 1)
              .setModel(RQModel.build(64, (byte) 1))
              .build();
      IndexParams params =
          IndexParams.builder()
              .setVectorIndexParams(VectorIndexParams.withIvfRqParams(DistanceType.L2, ivf, rq))
              .build();
      RuntimeException error =
          assertThrows(
              RuntimeException.class,
              () ->
                  dataset.createIndex(
                      IndexOptions.builder(
                              List.of(TestVectorDataset.vectorColumnName), IndexType.IVF_RQ, params)
                          .build()));
      assertTrue(causeChainContains(error, "dimension=64"), error.toString());
      assertTrue(causeChainContains(error, "dimension=32"), error.toString());
    }
  }

  @Test
  public void testIvfRqModelSettingsMismatch(@TempDir Path tempDir) throws Exception {
    try (TestVectorDataset fixture =
            new TestVectorDataset(tempDir.resolve("ivf_rq_wrong_settings"));
        Dataset dataset = fixture.create()) {
      IvfBuildParams ivf = new IvfBuildParams.Builder().setNumPartitions(2).build();
      RQModel model = RQModel.build(32, (byte) 3);

      assertCreateIvfRqIndexFails(
          dataset,
          ivf,
          new RQBuildParams.Builder().setNumBits((byte) 1).setModel(model).build(),
          "num_bits=3",
          "requested num_bits=1");
      assertCreateIvfRqIndexFails(
          dataset,
          ivf,
          new RQBuildParams.Builder()
              .setNumBits((byte) 3)
              .setRotationType(RQRotationType.MATRIX)
              .setModel(model)
              .build(),
          "rotation_type=Fast",
          "requested rotation_type=Matrix");
    }
  }

  /**
   * Regression test for the metric_type passthrough in the JNI VectorTrainer.
   *
   * <p>Before this fix, {@code trainIvfCentroids} hardcoded {@code MetricType::L2} on the Rust
   * side, so users requesting a non-L2 metric got centroids clustered on L2 geometry while
   * per-fragment encoders later quantized using the requested metric — silently degraded recall.
   *
   * <p>This test trains the same dataset twice with L2 and Cosine and asserts the centroid arrays
   * differ. With the bug present, the two arrays were identical because both paths fell through to
   * L2.
   */
  @Test
  public void testTrainIvfCentroidsHonorsDistanceType(@TempDir Path tempDir) throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("ivf_centroids_metric"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        IvfBuildParams params =
            new IvfBuildParams.Builder().setNumPartitions(2).setMaxIters(10).build();

        float[] l2Centroids =
            VectorTrainer.trainIvfCentroids(
                dataset, TestVectorDataset.vectorColumnName, params, DistanceType.L2);
        float[] cosineCentroids =
            VectorTrainer.trainIvfCentroids(
                dataset, TestVectorDataset.vectorColumnName, params, DistanceType.Cosine);

        assertEquals(l2Centroids.length, cosineCentroids.length);
        assertFalse(
            arraysApproximatelyEqual(l2Centroids, cosineCentroids),
            "L2 and Cosine centroids should differ — Cosine normalizes input before clustering."
                + " If they are equal, the metric is not being threaded into the trainer.");
      }
    }
  }

  /**
   * Regression test for the metric_type passthrough in PQ codebook training.
   *
   * <p>Cosine training normalizes the input vectors before k-means; L2 does not. So the resulting
   * codebooks must differ when the metric is honored.
   */
  @Test
  public void testTrainPqCodebookHonorsDistanceType(@TempDir Path tempDir) throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("pq_codebook_metric"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        PQBuildParams params =
            new PQBuildParams.Builder()
                .setNumSubVectors(2)
                .setNumBits(4)
                .setMaxIters(5)
                .setSampleRate(64)
                .build();

        float[] l2Codebook =
            VectorTrainer.trainPqCodebook(
                dataset, TestVectorDataset.vectorColumnName, params, DistanceType.L2);
        float[] cosineCodebook =
            VectorTrainer.trainPqCodebook(
                dataset, TestVectorDataset.vectorColumnName, params, DistanceType.Cosine);

        assertEquals(l2Codebook.length, cosineCodebook.length);
        assertFalse(
            arraysApproximatelyEqual(l2Codebook, cosineCodebook),
            "L2 and Cosine PQ codebooks should differ — Cosine normalizes the training data."
                + " If they are equal, the metric is not being threaded into the trainer.");
      }
    }
  }

  @ParameterizedTest
  @EnumSource(
      value = DistanceType.class,
      names = {"L2", "Cosine", "Dot"})
  public void testTrainPqCodebookWithIvfCentroids(DistanceType distanceType, @TempDir Path tempDir)
      throws Exception {
    try (TestVectorDataset fixture = new TestVectorDataset(tempDir.resolve("pq_with_ivf"));
        Dataset dataset = fixture.create()) {
      PQBuildParams params = new PQBuildParams.Builder().setNumSubVectors(2).setNumBits(4).build();
      float[] centroids = new float[32];
      if (distanceType == DistanceType.Cosine) {
        centroids[1] = 1.0f;
      } else {
        // Every coordinate in the fixture is between 0 and 2559.
        Arrays.fill(centroids, 4096.0f);
      }

      float[] codebook =
          VectorTrainer.trainPqCodebook(
              dataset, TestVectorDataset.vectorColumnName, params, distanceType, centroids);

      assertEquals(16 * centroids.length, codebook.length);
      if (distanceType == DistanceType.Cosine) {
        // The second coordinate is at least 1 before normalization and below 0.5 after.
        assertTrue(codebook[1] < -0.5f, "Expected PQ to learn from normalized residuals");
      } else {
        for (float value : codebook) {
          if (distanceType == DistanceType.L2) {
            assertTrue(value < 0.0f, "Expected PQ to learn from IVF residuals");
          } else {
            assertTrue(value >= 0.0f, "Expected dot-product PQ to learn from the original vectors");
          }
        }
      }
    }
  }

  @Test
  public void testTrainPqCodebookWithInt8Residuals(@TempDir Path tempDir) {
    Field vector =
        new Field(
            "vec",
            FieldType.notNullable(new ArrowType.FixedSizeList(2)),
            List.of(Field.notNullable("item", new ArrowType.Int(8, true))));
    String path = tempDir.resolve("pq_int8").toString();
    try (RootAllocator allocator = new RootAllocator();
        VectorSchemaRoot batch = VectorSchemaRoot.create(new Schema(List.of(vector)), allocator)) {
      batch.allocateNew();
      FixedSizeListVector vectors = (FixedSizeListVector) batch.getVector("vec");
      TinyIntVector values = (TinyIntVector) vectors.getDataVector();
      for (int row = 0; row < 32; row++) {
        vectors.setNotNull(row);
        values.setSafe(2 * row, row);
        values.setSafe(2 * row + 1, row + 1);
      }
      batch.setRowCount(32);

      try (Dataset empty =
              Dataset.write().allocator(allocator).uri(path).schema(batch.getSchema()).execute();
          Dataset dataset =
              Dataset.commit(
                  allocator,
                  path,
                  new FragmentOperation.Append(
                      Fragment.write().allocator(allocator).datasetUri(path).data(batch).execute()),
                  Optional.of(empty.version()))) {
        PQBuildParams params =
            new PQBuildParams.Builder().setNumSubVectors(2).setNumBits(4).build();
        float[] codebook =
            VectorTrainer.trainPqCodebook(
                dataset, "vec", params, DistanceType.L2, new float[] {200.5f, 200.5f});
        assertEquals(16 * 2, codebook.length);
        for (float value : codebook) {
          assertTrue(value < -128.0f, "Expected a residual outside the Int8 range");
        }
      }
    }
  }

  private static boolean arraysApproximatelyEqual(float[] a, float[] b) {
    if (a.length != b.length) {
      return false;
    }
    final float epsilon = 1e-6f;
    for (int i = 0; i < a.length; i++) {
      if (Math.abs(a[i] - b[i]) > epsilon) {
        return false;
      }
    }
    return true;
  }

  @Test
  public void testSqRejectsIncompatibleModelsAndInvalidSettings(@TempDir Path tempDir)
      throws Exception {
    try (TestVectorDataset fixture = new TestVectorDataset(tempDir.resolve("sq_model_validation"));
        TestVectorDataset trainingFixture =
            new TestVectorDataset(tempDir.resolve("sq_training"), 0, 16);
        Dataset dataset = fixture.create();
        Dataset trainingDataset = trainingFixture.create()) {
      String column = TestVectorDataset.vectorColumnName;
      SQBuildParams defaults = new SQBuildParams.Builder().build();
      SQModel model = VectorTrainer.trainSqModel(trainingDataset, column, defaults);
      assertEquals(16, model.getDimension());
      assertEquals(8, model.getNumBits());
      assertThrows(IllegalArgumentException.class, () -> SQModel.fromBytes(new byte[0]));
      Map<SQBuildParams, String> invalidSettings =
          Map.of(
              new SQBuildParams.Builder().setNumBits((short) 4).setModel(model).build(),
              "requested dimension 16 and num_bits 4",
              new SQBuildParams.Builder().setSampleRate(0).build(),
              "SQ sample_rate must be greater than zero",
              new SQBuildParams.Builder().setSampleRate(-1).build(),
              "getSampleRate returned -1",
              new SQBuildParams.Builder().setNumBits((short) -1).build(),
              "getNumBits returned -1");
      for (Map.Entry<SQBuildParams, String> invalid : invalidSettings.entrySet()) {
        IllegalArgumentException error =
            assertThrows(
                IllegalArgumentException.class,
                () -> VectorTrainer.trainSqModel(trainingDataset, column, invalid.getKey()));
        assertTrue(causeChainContains(error, invalid.getValue()), error.toString());
      }
      assertThrows(
          IllegalArgumentException.class,
          () ->
              VectorTrainer.trainSqModel(trainingDataset, column, defaults, DistanceType.Hamming));
      IvfBuildParams ivf = new IvfBuildParams.Builder().setNumPartitions(1).setMaxIters(1).build();
      SQBuildParams sq = new SQBuildParams.Builder().setModel(model).build();
      IndexParams params =
          IndexParams.builder()
              .setVectorIndexParams(new VectorIndexParams.Builder(ivf).setSqParams(sq).build())
              .build();
      IndexOptions options =
          IndexOptions.builder(List.of(column), IndexType.IVF_SQ, params).build();
      IllegalArgumentException error =
          assertThrows(IllegalArgumentException.class, () -> dataset.createIndex(options));
      assertTrue(causeChainContains(error, "SQ model dimension 16"), error.toString());
      assertTrue(causeChainContains(error, "requested dimension 32"), error.toString());
    }
  }

  private static boolean causeChainContains(Throwable failure, String expected) {
    for (Throwable current = failure; current != null; current = current.getCause()) {
      if (current.getMessage() != null && current.getMessage().contains(expected)) {
        return true;
      }
    }
    return false;
  }

  private static void assertCreateIvfRqIndexFails(
      Dataset dataset, IvfBuildParams ivf, RQBuildParams rq, String... expectedCauseMessages) {
    IndexParams params =
        IndexParams.builder()
            .setVectorIndexParams(VectorIndexParams.withIvfRqParams(DistanceType.L2, ivf, rq))
            .build();
    RuntimeException error =
        assertThrows(
            RuntimeException.class,
            () ->
                dataset.createIndex(
                    IndexOptions.builder(
                            List.of(TestVectorDataset.vectorColumnName), IndexType.IVF_RQ, params)
                        .build()));
    for (String expected : expectedCauseMessages) {
      assertTrue(
          causeChainContains(error, expected),
          "Expected cause containing '" + expected + "', got: " + error);
    }
  }
}
