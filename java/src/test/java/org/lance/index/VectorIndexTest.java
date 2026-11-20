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
import org.lance.index.vector.PQBuildParams;
import org.lance.index.vector.RQBuildParams;
import org.lance.index.vector.RQModel;
import org.lance.index.vector.RQRotationType;
import org.lance.index.vector.SQBuildParams;
import org.lance.index.vector.SQModel;
import org.lance.index.vector.VectorIndexParams;
import org.lance.index.vector.VectorTrainer;
import org.lance.ipc.AsyncScanner;
import org.lance.ipc.LanceScanner;
import org.lance.ipc.Query;
import org.lance.ipc.ScanOptions;

import org.apache.arrow.memory.RootAllocator;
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

import java.nio.file.Path;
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

  @Test
  public void testCreateIvfSqIndexDistributively(@TempDir Path tempDir) throws Exception {
    try (TestVectorDataset testVectorDataset =
        new TestVectorDataset(tempDir.resolve("merge_ivfsq_index_metadata"))) {
      try (Dataset dataset = testVectorDataset.create()) {
        List<Fragment> fragments = dataset.getFragments();
        assertTrue(
            fragments.size() >= 2,
            "Expected dataset to have at least two fragments for distributed indexing");

        int numPartitions = 2;
        short numBits = 8;

        IvfBuildParams ivfTrainParams =
            new IvfBuildParams.Builder().setNumPartitions(numPartitions).setMaxIters(1).build();

        SQBuildParams sqParams =
            new SQBuildParams.Builder().setNumBits(numBits).setSampleRate(256).build();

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
            new VectorIndexParams.Builder(ivfParams)
                .setDistanceType(DistanceType.L2)
                .setSqParams(sqParams)
                .build();

        IndexParams indexParams =
            IndexParams.builder().setVectorIndexParams(vectorIndexParams).build();

        Index firstSegment =
            dataset.createIndex(
                IndexOptions.builder(
                        Collections.singletonList(TestVectorDataset.vectorColumnName),
                        IndexType.IVF_SQ,
                        indexParams)
                    .withIndexName(TestVectorDataset.indexName)
                    .withFragmentIds(Collections.singletonList(fragments.get(0).getId()))
                    .build());

        Index secondSegment =
            dataset.createIndex(
                IndexOptions.builder(
                        Collections.singletonList(TestVectorDataset.vectorColumnName),
                        IndexType.IVF_SQ,
                        indexParams)
                    .withIndexName(TestVectorDataset.indexName)
                    .withFragmentIds(Collections.singletonList(fragments.get(1).getId()))
                    .build());

        assertFalse(
            dataset.listIndexes().contains(TestVectorDataset.indexName),
            "Partially created IVF_SQ index should not present before commit");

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
  @EnumSource(
      value = IndexType.class,
      names = {"IVF_RQ", "IVF_HNSW_RQ"})
  public void testCreateIvfRqIndex(IndexType indexType, @TempDir Path tempDir) throws Exception {
    Path datasetPath = tempDir.resolve(indexType.name().toLowerCase());

    try (TestVectorDataset testVectorDataset = new TestVectorDataset(datasetPath)) {
      try (Dataset dataset = testVectorDataset.create()) {
        IvfBuildParams ivf = new IvfBuildParams.Builder().setNumPartitions(2).build();
        RQBuildParams rq =
            new RQBuildParams.Builder()
                .setNumBits((byte) 1)
                .setRotationType(RQRotationType.MATRIX)
                .build();

        VectorIndexParams vectorIndexParams =
            indexType == IndexType.IVF_HNSW_RQ
                ? VectorIndexParams.withIvfHnswRqParams(
                    DistanceType.L2, ivf, new HnswBuildParams.Builder().build(), rq)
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
        List<?> segments = (List<?>) stats.get("segments");
        Map<?, ?> segment = (Map<?, ?>) segments.get(0);
        assertEquals("matrix", ((Map<?, ?>) segment.get("sub_index")).get("rotation_type"));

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

  @ParameterizedTest
  @CsvSource({"IVF_RQ,L2", "IVF_SQ,L2", "IVF_SQ,Cosine", "IVF_SQ,Dot", "IVF_HNSW_SQ,L2"})
  public void testSharedModelEnablesPhysicalMerge(
      IndexType indexType, DistanceType metric, @TempDir Path tempDir) throws Exception {
    // Shift each fragment by one vector so independently trained SQ bounds would differ.
    try (TestVectorDataset fixture =
            new TestVectorDataset(tempDir.resolve("shared_vector_model"), 32);
        Dataset dataset = fixture.create()) {
      List<Fragment> fragments = dataset.getFragments();
      IvfBuildParams training =
          new IvfBuildParams.Builder().setNumPartitions(2).setMaxIters(1).build();
      float[] centroids =
          VectorTrainer.trainIvfCentroids(
              dataset, TestVectorDataset.vectorColumnName, training, metric);
      IvfBuildParams ivf =
          new IvfBuildParams.Builder()
              .setNumPartitions(2)
              .setMaxIters(1)
              .setCentroids(centroids)
              .build();
      VectorIndexParams.Builder vectorParams =
          new VectorIndexParams.Builder(ivf).setDistanceType(metric);
      if (indexType == IndexType.IVF_RQ) {
        RQModel model = RQModel.fromBytes(RQModel.build(32, (byte) 1).toBytes());
        vectorParams.setRqParams(
            new RQBuildParams.Builder().setNumBits((byte) 1).setModel(model).build());
      } else {
        SQModel model =
            VectorTrainer.trainSqModel(
                dataset,
                TestVectorDataset.vectorColumnName,
                new SQBuildParams.Builder().build(),
                metric);
        byte[] bytes = model.toBytes();
        SQModel restored = SQModel.fromBytes(bytes);
        assertEquals(32, restored.getDimension());
        assertEquals(8, restored.getNumBits());
        assertArrayEquals(bytes, restored.toBytes());
        Arrays.fill(bytes, (byte) 0);
        assertArrayEquals(model.toBytes(), restored.toBytes());
        // A worker with a model must not sample or retrain, even with sampleRate=0.
        vectorParams.setSqParams(
            new SQBuildParams.Builder().setSampleRate(0).setModel(restored).build());
      }
      if (indexType == IndexType.IVF_HNSW_SQ) {
        vectorParams.setHnswParams(new HnswBuildParams.Builder().build());
      }
      IndexParams params = IndexParams.builder().setVectorIndexParams(vectorParams.build()).build();

      Index first =
          dataset.createIndex(
              IndexOptions.builder(List.of(TestVectorDataset.vectorColumnName), indexType, params)
                  .withIndexName(TestVectorDataset.indexName)
                  .withFragmentIds(List.of(fragments.get(0).getId()))
                  .build());
      Index second =
          dataset.createIndex(
              IndexOptions.builder(List.of(TestVectorDataset.vectorColumnName), indexType, params)
                  .withIndexName(TestVectorDataset.indexName)
                  .withFragmentIds(List.of(fragments.get(1).getId()))
                  .build());
      float[] key = new float[32];
      for (int i = 0; i < key.length; i++) {
        key[i] = 32 + i;
      }
      Query query =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(key)
              .setDistanceType(metric)
              .setK(2)
              .setNprobes(2)
              .build();
      dataset.commitExistingIndexSegments(
          TestVectorDataset.indexName, TestVectorDataset.vectorColumnName, List.of(first, second));
      Set<Integer> expected = metric == DistanceType.Dot ? Set.of(79, 159) : Set.of(1, 80);
      // The two exact L2 matches come from different segments.
      int requiredMatches = indexType == IndexType.IVF_SQ && metric == DistanceType.L2 ? 2 : 1;
      assertSharedModelRecall(
          dataset, query, List.of(first.uuid(), second.uuid()), expected, requiredMatches);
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

      assertSharedModelRecall(dataset, query, List.of(merged.uuid()), expected, requiredMatches);
    }
  }

  private static void assertSharedModelRecall(
      Dataset dataset, Query query, List<UUID> segments, Set<Integer> expected, int requiredMatches)
      throws Exception {
    ScanOptions options = new ScanOptions.Builder().nearest(query).indexSegments(segments).build();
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
      long matches = actual.stream().filter(expected::contains).count();
      assertTrue(
          matches >= requiredMatches,
          () ->
              "Expected at least "
                  + requiredMatches
                  + " matches from "
                  + expected
                  + ", got "
                  + actual);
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

  @ParameterizedTest
  @EnumSource(
      value = IndexType.class,
      names = {"IVF_SQ", "IVF_HNSW_SQ"})
  public void testSqRejectsIncompatibleModelsAndInvalidSettings(
      IndexType indexType, @TempDir Path tempDir) throws Exception {
    try (TestVectorDataset fixture = new TestVectorDataset(tempDir.resolve("sq_model_validation"));
        Dataset dataset = fixture.create()) {
      String column = TestVectorDataset.vectorColumnName;
      SQBuildParams defaults = new SQBuildParams.Builder().build();
      SQModel raw = VectorTrainer.trainSqModel(dataset, column, defaults);
      assertThrows(IllegalArgumentException.class, () -> SQModel.fromBytes(new byte[0]));
      assertThrows(
          IllegalArgumentException.class, () -> SQModel.fromBytes(new byte[] {(byte) 255}));
      for (SQBuildParams invalid :
          List.of(
              new SQBuildParams.Builder().setNumBits((short) 4).setModel(raw).build(),
              new SQBuildParams.Builder().setSampleRate(0).build(),
              new SQBuildParams.Builder().setSampleRate(-1).build())) {
        assertThrows(
            IllegalArgumentException.class,
            () -> VectorTrainer.trainSqModel(dataset, column, invalid));
      }
      assertThrows(
          IllegalArgumentException.class,
          () -> VectorTrainer.trainSqModel(dataset, column, defaults, DistanceType.Hamming));
      IvfBuildParams training =
          new IvfBuildParams.Builder().setNumPartitions(1).setMaxIters(1).build();
      IvfBuildParams ivf =
          new IvfBuildParams.Builder()
              .setNumPartitions(1)
              .setCentroids(
                  VectorTrainer.trainIvfCentroids(dataset, column, training, DistanceType.Cosine))
              .build();
      VectorIndexParams.Builder vectorParams =
          new VectorIndexParams.Builder(ivf)
              .setDistanceType(DistanceType.Cosine)
              .setSqParams(
                  new SQBuildParams.Builder().setModel(SQModel.fromBytes(raw.toBytes())).build());
      if (indexType == IndexType.IVF_HNSW_SQ) {
        vectorParams.setHnswParams(new HnswBuildParams.Builder().build());
      }
      IndexParams params = IndexParams.builder().setVectorIndexParams(vectorParams.build()).build();
      IndexOptions options =
          IndexOptions.builder(List.of(column), indexType, params)
              .withFragmentIds(List.of(dataset.getFragments().get(0).getId()))
              .build();
      IllegalArgumentException error =
          assertThrows(IllegalArgumentException.class, () -> dataset.createIndex(options));
      assertTrue(causeChainContains(error, "cannot encode vectors"), error.toString());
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
