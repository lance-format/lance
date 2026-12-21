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
import org.lance.index.vector.IvfBuildParams;
import org.lance.index.vector.PQBuildParams;
import org.lance.index.vector.PartitionArtifactBuilder;
import org.lance.index.vector.VectorIndexParams;
import org.lance.ipc.LanceScanner;
import org.lance.ipc.Query;
import org.lance.ipc.ScanOptions;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.Float4Vector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.UInt1Vector;
import org.apache.arrow.vector.UInt4Vector;
import org.apache.arrow.vector.UInt8Vector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.complex.FixedSizeListVector;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.FloatingPointPrecision;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.channels.Channels;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class PartitionArtifactBuilderTest {

  private static Schema artifactSchema(int codeWidth) {
    return new Schema(
        List.of(
            new Field("_rowid", FieldType.notNullable(new ArrowType.Int(64, false)), null),
            new Field("__ivf_part_id", FieldType.notNullable(new ArrowType.Int(32, false)), null),
            new Field(
                "__pq_code",
                FieldType.nullable(new ArrowType.FixedSizeList(codeWidth)),
                List.of(
                    new Field("item", FieldType.nullable(new ArrowType.Int(8, false)), null)))));
  }

  private static VectorSchemaRoot encodedBatch(
      BufferAllocator allocator, long[] rowIds, int[] partIds, byte[] codes, int codeWidth) {
    VectorSchemaRoot root = VectorSchemaRoot.create(artifactSchema(codeWidth), allocator);
    root.allocateNew();
    UInt8Vector rowIdVec = (UInt8Vector) root.getVector("_rowid");
    UInt4Vector partVec = (UInt4Vector) root.getVector("__ivf_part_id");
    FixedSizeListVector codeList = (FixedSizeListVector) root.getVector("__pq_code");
    UInt1Vector codeValues = (UInt1Vector) codeList.getDataVector();
    for (int row = 0; row < rowIds.length; row++) {
      rowIdVec.setSafe(row, rowIds[row]);
      partVec.setSafe(row, partIds[row]);
      codeList.setNotNull(row);
      for (int b = 0; b < codeWidth; b++) {
        codeValues.setSafe(row * codeWidth + b, codes[row * codeWidth + b]);
      }
    }
    root.setRowCount(rowIds.length);
    return root;
  }

  private static Dataset writeSharedDataset(
      BufferAllocator allocator, Path uri, boolean enableStableRowIds) throws Exception {
    Schema schema =
        new Schema(
            List.of(
                new Field("id", FieldType.nullable(new ArrowType.Int(32, true)), null),
                new Field(
                    "vector",
                    FieldType.nullable(new ArrowType.FixedSizeList(4)),
                    List.of(
                        new Field(
                            "item",
                            FieldType.nullable(
                                new ArrowType.FloatingPoint(FloatingPointPrecision.SINGLE)),
                            null)))));
    int[] appIds = {0, 1, 4, 5, 2, 3, 6};
    float[][] source = {
      {1.25f, 0.0f, 5.25f, 0.0f},
      {5.25f, 0.0f, 1.25f, 0.0f},
      {2.25f, 0.0f, 7.25f, 0.0f},
      {7.25f, 0.0f, 2.25f, 0.0f},
      null,
      {Float.NaN, 0.0f, 1.0f, 0.0f},
      {3.0f, 0.0f, 4.0f, 0.0f},
    };
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (VectorSchemaRoot batch = VectorSchemaRoot.create(schema, allocator);
        ArrowStreamWriter writer = new ArrowStreamWriter(batch, null, Channels.newChannel(out))) {
      batch.allocateNew();
      IntVector idVec = (IntVector) batch.getVector("id");
      FixedSizeListVector vecList = (FixedSizeListVector) batch.getVector("vector");
      Float4Vector values = (Float4Vector) vecList.getDataVector();
      writer.start();
      for (int row = 0; row < appIds.length; row++) {
        int appId = appIds[row];
        idVec.setSafe(row, appId);
        if (source[appId] == null) {
          vecList.setNull(row);
        } else {
          vecList.setNotNull(row);
          for (int d = 0; d < 4; d++) {
            values.setSafe(row * 4 + d, source[appId][d]);
          }
        }
      }
      batch.setRowCount(appIds.length);
      writer.writeBatch();
      writer.end();
    }
    try (ArrowStreamReader reader =
        new ArrowStreamReader(new ByteArrayInputStream(out.toByteArray()), allocator)) {
      Dataset dataset =
          Dataset.write()
              .allocator(allocator)
              .reader(reader)
              .uri(uri.toString())
              .maxRowsPerFile(4)
              .maxRowsPerGroup(4)
              .enableStableRowIds(enableStableRowIds)
              .execute();
      assertEquals(2, dataset.getFragments().size());
      dataset.delete("id = 6");
      return dataset;
    }
  }

  private static Map<Integer, Long> scanRowIds(Dataset dataset) throws Exception {
    Map<Integer, Long> result = new HashMap<>();
    ScanOptions options = new ScanOptions.Builder().columns(List.of("id")).withRowId(true).build();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        IntVector ids = (IntVector) root.getVector("id");
        UInt8Vector rowIds = (UInt8Vector) root.getVector("_rowid");
        for (int row = 0; row < root.getRowCount(); row++) {
          result.put(ids.get(row), rowIds.get(row));
        }
      }
    }
    return result;
  }

  private static float[] sharedCentroids() {
    float[] centroids = new float[12];
    Arrays.fill(centroids, 8, 12, 100.0f);
    return centroids;
  }

  private static float[] sharedCodebook(int numBits) {
    int numCodewords = 1 << numBits;
    float[] codebook = new float[2 * numCodewords * 2];
    int offset = 0;
    for (int sub = 0; sub < 2; sub++) {
      for (int code = 0; code < numCodewords; code++) {
        codebook[offset++] = code;
        codebook[offset++] = 0.0f;
      }
    }
    return codebook;
  }

  private static void deleteTree(Path dir) throws IOException {
    try (Stream<Path> walk = Files.walk(dir)) {
      walk.sorted(Comparator.reverseOrder())
          .forEach(
              path -> {
                try {
                  Files.deleteIfExists(path);
                } catch (IOException e) {
                  throw new RuntimeException(e);
                }
              });
    }
  }

  @ParameterizedTest
  @ValueSource(ints = {4, 8})
  public void testRoundtripAndSearch(int numBits, @TempDir Path tempDir) throws Exception {
    Path dsDir = tempDir.resolve("ds_" + numBits);
    Path artifactDir = tempDir.resolve("artifact_" + numBits);
    int codeWidth = numBits == 4 ? 1 : 2;
    byte[] firstCodes = numBits == 4 ? new byte[] {0x51, 0x15} : new byte[] {1, 5, 5, 1};
    byte[] secondCodes = numBits == 4 ? new byte[] {0x72, 0x27} : new byte[] {2, 7, 7, 2};

    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      try (Dataset dataset = writeSharedDataset(allocator, dsDir, numBits == 4)) {
        Map<Integer, Long> rowIds = scanRowIds(dataset);
        List<String> files;
        try (PartitionArtifactBuilder writer =
            PartitionArtifactBuilder.builder(artifactDir.toString(), 3, codeWidth)
                .storageOptions(Collections.emptyMap())
                .open()) {
          // Release first batch immediately to confirm Rust copied the rows.
          try (VectorSchemaRoot first =
              encodedBatch(
                  allocator,
                  new long[] {rowIds.get(0), rowIds.get(1)},
                  new int[] {1, 0},
                  firstCodes,
                  codeWidth)) {
            writer.appendBatch(first);
          }
          try (VectorSchemaRoot second =
              encodedBatch(
                  allocator,
                  new long[] {rowIds.get(2), rowIds.get(3)},
                  new int[] {1, 0},
                  secondCodes,
                  codeWidth)) {
            writer.appendBatch(second);
          }
          files = writer.finish("metadata.json", 0.5);
        }
        assertEquals(
            List.of(
                "manifest.json", "partitions/bucket-00000.lance", "partitions/bucket-00001.lance"),
            files);
        ObjectMapper mapper = new ObjectMapper();
        JsonNode manifest = mapper.readTree(Files.readString(artifactDir.resolve("manifest.json")));
        assertEquals("metadata.json", manifest.get("metadata_file").asText());
        assertEquals(0.5, manifest.get("total_loss").asDouble(), 1e-6);
        List<Integer> partitionRows = new ArrayList<>();
        for (JsonNode partition : manifest.get("partitions")) {
          partitionRows.add(partition.get("num_rows").asInt());
        }
        assertEquals(List.of(2, 2, 0), partitionRows);

        IvfBuildParams ivf =
            new IvfBuildParams.Builder()
                .setNumPartitions(3)
                .setCentroids(sharedCentroids())
                .setPrecomputedPartitionArtifactUri(artifactDir.toString())
                .setStorageOptions(Collections.emptyMap())
                .build();
        PQBuildParams pq =
            new PQBuildParams.Builder()
                .setNumSubVectors(2)
                .setNumBits(numBits)
                .setCodebook(sharedCodebook(numBits))
                .build();
        IndexParams params =
            IndexParams.builder()
                .setVectorIndexParams(VectorIndexParams.withIvfPqParams(DistanceType.L2, ivf, pq))
                .build();
        dataset.createIndex(
            IndexOptions.builder(List.of("vector"), IndexType.IVF_PQ, params).build());
      }
      deleteTree(artifactDir);

      try (Dataset reopened = Dataset.open().allocator(allocator).uri(dsDir.toString()).build()) {
        float[] queryVec = {2.0f, 0.0f, 7.0f, 0.0f};
        Query indexedQuery =
            new Query.Builder()
                .setColumn("vector")
                .setKey(queryVec)
                .setK(2)
                .setMinimumNprobes(3)
                .setMaximumNprobes(3)
                .setDistanceType(DistanceType.L2)
                .setUseIndex(true)
                .build();
        List<Integer> indexedIds = new ArrayList<>();
        List<Float> indexedDistances = new ArrayList<>();
        runQuery(
            reopened,
            new ScanOptions.Builder()
                .columns(List.of("id"))
                .nearest(indexedQuery)
                .fastSearch(true)
                .build(),
            indexedIds,
            indexedDistances);
        assertEquals(2, indexedIds.get(0));
        assertEquals(0.0f, indexedDistances.get(0), 1e-6f);

        Query exactQuery =
            new Query.Builder()
                .setColumn("vector")
                .setKey(queryVec)
                .setK(2)
                .setDistanceType(DistanceType.L2)
                .setUseIndex(false)
                .build();
        List<Integer> exactIds = new ArrayList<>();
        List<Float> exactDistances = new ArrayList<>();
        runQuery(
            reopened,
            new ScanOptions.Builder()
                .columns(List.of("id"))
                .filter("id < 4")
                .nearest(exactQuery)
                .fastSearch(false)
                .build(),
            exactIds,
            exactDistances);
        assertTrue(exactDistances.get(0) > 0.0f);
        Set<Integer> overlap = new HashSet<>(indexedIds);
        overlap.retainAll(exactIds);
        assertTrue(overlap.size() / 2.0 >= 0.5);

        Query allFourQuery =
            new Query.Builder()
                .setColumn("vector")
                .setKey(queryVec)
                .setK(4)
                .setMinimumNprobes(3)
                .setMaximumNprobes(3)
                .setDistanceType(DistanceType.L2)
                .setUseIndex(true)
                .build();
        List<Integer> allIds = new ArrayList<>();
        runQuery(
            reopened,
            new ScanOptions.Builder()
                .columns(List.of("id"))
                .nearest(allFourQuery)
                .fastSearch(true)
                .build(),
            allIds,
            new ArrayList<>());
        Collections.sort(allIds);
        assertEquals(List.of(0, 1, 2, 3), allIds);
      }
      assertEquals(0L, allocator.getAllocatedMemory());
    }
  }

  private static void runQuery(
      Dataset dataset, ScanOptions options, List<Integer> idsOut, List<Float> distancesOut)
      throws Exception {
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        IntVector ids = (IntVector) root.getVector("id");
        Float4Vector distances = (Float4Vector) root.getVector("_distance");
        for (int row = 0; row < root.getRowCount(); row++) {
          idsOut.add(ids.get(row));
          distancesOut.add(distances.get(row));
        }
      }
    }
  }

  @Test
  public void testValidationLifecycleAllocatorsAndGrouping(@TempDir Path tempDir) throws Exception {
    Path uri = tempDir.resolve("validation");
    assertThrows(IllegalArgumentException.class, () -> PartitionArtifactBuilder.builder(" ", 2, 1));
    assertThrows(IllegalArgumentException.class, () -> PartitionArtifactBuilder.builder("x", 0, 1));
    assertThrows(IllegalArgumentException.class, () -> PartitionArtifactBuilder.builder("x", 2, 0));
    assertThrows(
        IllegalArgumentException.class,
        () -> PartitionArtifactBuilder.builder("x", 2, 1).flushWorkers(0));
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new IvfBuildParams.Builder()
                .setStorageOptions(Map.of("secret", "do-not-print"))
                .build());

    Map<String, String> mutableOpts = new HashMap<>();
    mutableOpts.put("k", "sensitive-value");
    IvfBuildParams ivfWithOpts =
        new IvfBuildParams.Builder()
            .setPrecomputedPartitionArtifactUri(uri.toString())
            .setStorageOptions(mutableOpts)
            .build();
    mutableOpts.put("k", "mutated");
    assertEquals("sensitive-value", ivfWithOpts.getStorageOptions().orElseThrow().get("k"));
    assertFalse(ivfWithOpts.toString().contains("sensitive-value"));
    assertFalse(ivfWithOpts.toString().contains(uri.toString()));

    try (RootAllocator root = new RootAllocator(Long.MAX_VALUE);
        RootAllocator otherRoot = new RootAllocator(Long.MAX_VALUE);
        BufferAllocator childA = root.newChildAllocator("a", 0, Long.MAX_VALUE);
        BufferAllocator childB = root.newChildAllocator("b", 0, Long.MAX_VALUE)) {
      try (PartitionArtifactBuilder writer =
          PartitionArtifactBuilder.builder(uri.toString(), 3, 1).open()) {
        // Mixed root allocators rejected before export.
        try (UInt8Vector r = new UInt8Vector("_rowid", root);
            UInt4Vector p = new UInt4Vector("__ivf_part_id", otherRoot);
            FixedSizeListVector c = FixedSizeListVector.empty("__pq_code", 1, root);
            VectorSchemaRoot mixed = new VectorSchemaRoot(List.of(r, p, c))) {
          assertThrows(IllegalArgumentException.class, () -> writer.appendBatch(mixed));
        }
        // Child allocators under the same root are accepted.
        try (UInt8Vector r = new UInt8Vector("_rowid", childA);
            UInt4Vector p = new UInt4Vector("__ivf_part_id", childB);
            FixedSizeListVector c =
                new FixedSizeListVector(
                    "__pq_code",
                    childA,
                    FieldType.nullable(new ArrowType.FixedSizeList(1)),
                    null)) {
          c.addOrGetVector(FieldType.nullable(new ArrowType.Int(8, false)));
          r.setSafe(0, 1L);
          p.setSafe(0, 0);
          c.setNotNull(0);
          ((UInt1Vector) c.getDataVector()).setSafe(0, (byte) 7);
          try (VectorSchemaRoot sharedRoot = new VectorSchemaRoot(List.of(r, p, c))) {
            sharedRoot.setRowCount(1);
            writer.appendBatch(sharedRoot);
          }
        }
        // Bad partition and wrong code width leave writer usable.
        try (VectorSchemaRoot badPart =
            encodedBatch(root, new long[] {2L}, new int[] {3}, new byte[] {1}, 1)) {
          assertThrows(IllegalArgumentException.class, () -> writer.appendBatch(badPart));
        }
        try (VectorSchemaRoot badWidth =
            encodedBatch(root, new long[] {2L}, new int[] {0}, new byte[] {1, 2}, 2)) {
          assertThrows(IllegalArgumentException.class, () -> writer.appendBatch(badWidth));
        }
        // Non-finite loss leaves writer usable for retry.
        assertThrows(
            IllegalArgumentException.class,
            () -> writer.finish("metadata.json", Double.POSITIVE_INFINITY));
        List<String> files = writer.finish("metadata.json");
        assertEquals("manifest.json", files.get(0));
        assertThrows(IllegalStateException.class, () -> writer.finish("metadata.json"));
        try (VectorSchemaRoot extra =
            encodedBatch(root, new long[] {3L}, new int[] {0}, new byte[] {1}, 1)) {
          assertThrows(IllegalStateException.class, () -> writer.appendBatch(extra));
        }
        writer.close();
      }

      Path earlyCloseDir = tempDir.resolve("early_close");
      try (PartitionArtifactBuilder writer =
              PartitionArtifactBuilder.builder(earlyCloseDir.toString(), 2, 1).open();
          VectorSchemaRoot batch =
              encodedBatch(root, new long[] {1L}, new int[] {0}, new byte[] {1}, 1)) {
        writer.appendBatch(batch);
        writer.close();
        writer.close();
      }
      assertFalse(Files.exists(earlyCloseDir.resolve("manifest.json")));

      Path groupedDir = tempDir.resolve("grouped");
      try (PartitionArtifactBuilder writer =
              PartitionArtifactBuilder.builder(groupedDir.toString(), 257, 1)
                  .flushWorkers(1)
                  .groupedPartitions(true)
                  .open();
          VectorSchemaRoot batch =
              encodedBatch(root, new long[] {1L, 2L}, new int[] {0, 1}, new byte[] {1, 2}, 1)) {
        writer.appendBatch(batch);
        List<String> files = writer.finish("metadata.json");
        assertEquals(2, files.size());
        assertEquals("manifest.json", files.get(0));
      }

      Path blockedDir = tempDir.resolve("blocked");
      Files.createDirectories(blockedDir);
      Files.write(blockedDir.resolve("partitions"), new byte[0]);
      try (PartitionArtifactBuilder writer =
              PartitionArtifactBuilder.builder(blockedDir.toString(), 2, 1).open();
          VectorSchemaRoot batch =
              encodedBatch(root, new long[] {1L}, new int[] {0}, new byte[] {1}, 1)) {
        writer.appendBatch(batch);
        assertThrows(IOException.class, () -> writer.finish("metadata.json"));
        assertThrows(IllegalArgumentException.class, () -> writer.finish("metadata.json"));
      }
      assertFalse(Files.exists(blockedDir.resolve("manifest.json")));

      assertEquals(0L, root.getAllocatedMemory());
      assertEquals(0L, otherRoot.getAllocatedMemory());
    }
  }

  @Test
  public void testFinalizationRejections(@TempDir Path tempDir) throws Exception {
    Path dsDir = tempDir.resolve("ds");
    Path twoDir = tempDir.resolve("two");
    Path threeDir = tempDir.resolve("three");

    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset = writeSharedDataset(allocator, dsDir, false)) {
      long baseVersion = dataset.version();
      List<String> baseIndexes = dataset.listIndexes();
      Map<Integer, Long> rowIds = scanRowIds(dataset);

      for (int count : new int[] {2, 3}) {
        Path out = count == 2 ? twoDir : threeDir;
        try (PartitionArtifactBuilder writer =
                PartitionArtifactBuilder.builder(out.toString(), count, 2).open();
            VectorSchemaRoot batch =
                encodedBatch(
                    allocator,
                    new long[] {rowIds.get(0), rowIds.get(1)},
                    new int[] {1, 0},
                    new byte[] {1, 5, 5, 1},
                    2)) {
          writer.appendBatch(batch);
          writer.finish("metadata.json");
        }
      }

      IvfBuildParams mismatchIvf =
          new IvfBuildParams.Builder()
              .setNumPartitions(3)
              .setCentroids(sharedCentroids())
              .setPrecomputedPartitionArtifactUri(twoDir.toString())
              .build();
      PQBuildParams pq =
          new PQBuildParams.Builder()
              .setNumSubVectors(2)
              .setNumBits(8)
              .setCodebook(sharedCodebook(8))
              .build();
      IllegalArgumentException mismatch =
          assertThrows(
              IllegalArgumentException.class,
              () ->
                  dataset.createIndex(
                      IndexOptions.builder(
                              List.of("vector"),
                              IndexType.IVF_PQ,
                              IndexParams.builder()
                                  .setVectorIndexParams(
                                      VectorIndexParams.withIvfPqParams(
                                          DistanceType.L2, mismatchIvf, pq))
                                  .build())
                          .build()));
      assertTrue(mismatch.getMessage().contains("expected 3 IVF centroids"));

      IvfBuildParams validIvf =
          new IvfBuildParams.Builder()
              .setNumPartitions(3)
              .setCentroids(sharedCentroids())
              .setPrecomputedPartitionArtifactUri(threeDir.toString())
              .build();
      PQBuildParams missingCodebook =
          new PQBuildParams.Builder().setNumSubVectors(2).setNumBits(8).build();
      assertThrows(
          IllegalArgumentException.class,
          () ->
              dataset.createIndex(
                  IndexOptions.builder(
                          List.of("vector"),
                          IndexType.IVF_PQ,
                          IndexParams.builder()
                              .setVectorIndexParams(
                                  VectorIndexParams.withIvfPqParams(
                                      DistanceType.L2, validIvf, missingCodebook))
                              .build())
                      .build()));

      int firstFragId = dataset.getFragments().get(0).getId();
      assertThrows(
          IllegalArgumentException.class,
          () ->
              dataset.createIndex(
                  IndexOptions.builder(
                          List.of("vector"),
                          IndexType.IVF_PQ,
                          IndexParams.builder()
                              .setVectorIndexParams(
                                  VectorIndexParams.withIvfPqParams(DistanceType.L2, validIvf, pq))
                              .build())
                      .withFragmentIds(List.of(firstFragId))
                      .build()));

      try (Dataset reopened = Dataset.open().allocator(allocator).uri(dsDir.toString()).build()) {
        assertEquals(baseVersion, reopened.version());
        assertEquals(baseIndexes, reopened.listIndexes());
      }
    }
  }
}
