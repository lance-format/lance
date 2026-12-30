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

import org.lance.cleanup.CleanupPolicy;
import org.lance.compaction.PackEvacuationMetrics;
import org.lance.compaction.PackEvacuationOptions;
import org.lance.expire.ExpireVersionsPolicy;
import org.lance.operation.Append;

import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.LargeVarBinaryVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.complex.StructVector;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.FileTime;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class PackEvacuationTest {

  private static Field managedBlobField(String name) {
    return managedBlobField(name, null);
  }

  private static Field managedBlobField(String name, Long packFileSizeThreshold) {
    Map<String, String> metadata = new HashMap<>();
    metadata.put("ARROW:extension:name", "lance.blob.v2");
    metadata.put("lance-encoding:blob-inline-size-threshold", "0");
    if (packFileSizeThreshold != null) {
      metadata.put(
          "lance-encoding:blob-pack-file-size-threshold", String.valueOf(packFileSizeThreshold));
    }
    return new Field(
        name,
        new FieldType(true, ArrowType.Struct.INSTANCE, null, metadata),
        Arrays.asList(
            Field.nullable("data", ArrowType.LargeBinary.INSTANCE),
            Field.nullable("uri", ArrowType.Utf8.INSTANCE)));
  }

  private static byte[] payload(int id) {
    byte[] bytes = new byte[100];
    Arrays.fill(bytes, (byte) id);
    return bytes;
  }

  private static Dataset createManagedBlobDataset(
      BufferAllocator allocator,
      String path,
      int startId,
      int count,
      List<String> blobColumns,
      Map<String, String> schemaMetadata) {
    return createManagedBlobDataset(
        allocator, path, startId, count, blobColumns, Collections.emptyMap(), schemaMetadata);
  }

  private static Dataset createManagedBlobDataset(
      BufferAllocator allocator,
      String path,
      int startId,
      int count,
      List<String> blobColumns,
      Map<String, Long> packFileSizeThresholds,
      Map<String, String> schemaMetadata) {
    List<Field> fields = new ArrayList<>();
    fields.add(Field.notNullable("id", new ArrowType.Int(32, true)));
    for (String col : blobColumns) {
      fields.add(managedBlobField(col, packFileSizeThresholds.get(col)));
    }
    Schema schema = new Schema(fields, schemaMetadata);
    try (Dataset empty =
            Dataset.write()
                .allocator(allocator)
                .uri(path)
                .schema(schema)
                .dataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_2_2)
                .execute();
        VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      appendRows(path, allocator, empty, root, startId, count, blobColumns).close();
    }
    return Dataset.open().allocator(allocator).uri(path).build();
  }

  private static Dataset appendRows(
      String path,
      BufferAllocator allocator,
      Dataset current,
      VectorSchemaRoot root,
      int startId,
      int count,
      List<String> blobColumns) {
    root.allocateNew();
    IntVector ids = (IntVector) root.getVector("id");
    for (int i = 0; i < count; i++) {
      int id = startId + i;
      ids.setSafe(i, id);
      for (String col : blobColumns) {
        StructVector blobs = (StructVector) root.getVector(col);
        LargeVarBinaryVector data = (LargeVarBinaryVector) blobs.getChild("data");
        blobs.setIndexDefined(i);
        data.setSafe(i, payload(id));
      }
    }
    root.setRowCount(count);
    List<FragmentMetadata> fragments =
        Fragment.create(
            path,
            allocator,
            root,
            new WriteParams.Builder()
                .withMode(WriteParams.WriteMode.APPEND)
                .withDataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_2_2)
                .build());
    try (Transaction transaction =
        new Transaction.Builder()
            .readVersion(current.version())
            .operation(Append.builder().fragments(fragments).build())
            .build()) {
      return new CommitBuilder(current).execute(transaction);
    }
  }

  private static Set<Path> listBlobFiles(Path datasetPath) throws IOException {
    Path blobsDir = datasetPath.resolve("_blobs");
    if (!Files.exists(blobsDir)) {
      return Collections.emptySet();
    }
    try (Stream<Path> stream = Files.list(blobsDir)) {
      return stream.filter(p -> p.toString().endsWith(".blob")).collect(Collectors.toSet());
    }
  }

  private static void agePacksForCleanup(Set<Path> packs) throws IOException {
    // After version expiry, cleanup protects recent unverified uploads even with deleteUnverified.
    FileTime beforeUploadWindow = FileTime.from(Instant.now().minus(Duration.ofHours(1)));
    for (Path pack : packs) {
      Files.setLastModifiedTime(pack, beforeUploadWindow);
    }
  }

  @Test
  public void testRoutineEvacuationAndNoOp(@TempDir Path tempDir) throws Exception {
    Path datasetPath = tempDir.resolve("routine_evac");
    String uri = datasetPath.toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset =
            createManagedBlobDataset(
                allocator, uri, 0, 10, Collections.singletonList("blob"), Collections.emptyMap())) {
      dataset.delete("id < 6");
      long versionBefore = dataset.version();

      PackEvacuationMetrics metrics = dataset.evacuateBlobPacks();
      assertEquals(versionBefore + 1, dataset.version());
      assertEquals(1L, metrics.getFragmentsRewritten());
      assertEquals(1L, metrics.getObjectsEvacuated());
      assertEquals(400L, metrics.getLiveBytesRewritten());
      assertEquals(600L, metrics.getEstimatedBytesReclaimed());
      assertEquals(1L, metrics.getPacksWritten());

      long versionAfter = dataset.version();
      PackEvacuationMetrics noop = dataset.evacuateBlobPacks();
      assertEquals(new PackEvacuationMetrics(0, 0, 0, 0, 0), noop);
      assertEquals(versionAfter, dataset.version());

      List<BlobFile> blobs = dataset.takeBlobsByIndices(Arrays.asList(0L, 1L, 2L, 3L), "blob");
      for (int i = 0; i < blobs.size(); i++) {
        try (BlobFile blobFile = blobs.get(i)) {
          assertArrayEquals(payload(6 + i), blobFile.read());
        }
      }
    }
  }

  @Test
  public void testPinnedTagAndBranchSkippedInRoutineModeAndPurgedWithForce(@TempDir Path tempDir)
      throws Exception {
    Path datasetPath = tempDir.resolve("pinned_evac");
    String uri = datasetPath.toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset =
            createManagedBlobDataset(
                allocator, uri, 0, 10, Collections.singletonList("blob"), Collections.emptyMap())) {
      long v1 = dataset.version();
      Set<Path> oldFiles = listBlobFiles(datasetPath);
      assertEquals(1, oldFiles.size());
      agePacksForCleanup(oldFiles);
      Path oldPack = oldFiles.iterator().next();

      dataset.tags().create("pin", Ref.ofMain(v1));
      try (Dataset branch = dataset.createBranch("pin_branch", Ref.ofMain(v1))) {
        assertEquals(v1, branch.version());
      }

      dataset.delete("id < 6");
      long versionBefore = dataset.version();
      PackEvacuationMetrics routine = dataset.evacuateBlobPacks();
      assertEquals(new PackEvacuationMetrics(0, 0, 0, 0, 0), routine);
      assertEquals(versionBefore, dataset.version());

      PackEvacuationMetrics forced =
          dataset.evacuateBlobPacks(PackEvacuationOptions.builder().withForce(true).build());
      assertEquals(1L, forced.getObjectsEvacuated());
      assertEquals(400L, forced.getLiveBytesRewritten());
      assertEquals(versionBefore + 1, dataset.version());
      assertTrue(Files.exists(oldPack), "pinned pack must remain while tag and branch exist");

      dataset.tags().delete("pin");
      dataset.branches().delete("pin_branch");
      dataset.expireVersions(
          ExpireVersionsPolicy.builder().withBeforeVersion(dataset.version()).build());
      dataset.cleanupWithPolicy(
          CleanupPolicy.builder()
              .withBeforeVersion(dataset.version())
              .withDeleteUnverified(true)
              .build());
      assertFalse(Files.exists(oldPack), "old pack must be removed after unpin and cleanup");

      List<BlobFile> blobs = dataset.takeBlobsByIndices(Arrays.asList(0L, 1L, 2L, 3L), "blob");
      for (int i = 0; i < blobs.size(); i++) {
        try (BlobFile blobFile = blobs.get(i)) {
          assertArrayEquals(payload(6 + i), blobFile.read());
        }
      }
    }
  }

  @Test
  public void testMaxBytesToRewriteBudget(@TempDir Path tempDir) {
    Path datasetPath = tempDir.resolve("budget_evac");
    String uri = datasetPath.toString();
    List<String> cols = Collections.singletonList("blob");
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      try (Dataset initial =
              createManagedBlobDataset(allocator, uri, 0, 10, cols, Collections.emptyMap());
          VectorSchemaRoot root = VectorSchemaRoot.create(initial.getSchema(), allocator)) {
        try (Dataset d2 = appendRows(uri, allocator, initial, root, 10, 10, cols);
            Dataset d3 = appendRows(uri, allocator, d2, root, 20, 10, cols)) {
          d3.delete("id < 10 OR (id >= 10 AND id < 18) OR (id >= 20 AND id < 28)");

          // Only the two partially live fragments remain after deletion.
          long versionBefore = d3.version();
          PackEvacuationMetrics zeroBudget =
              d3.evacuateBlobPacks(
                  PackEvacuationOptions.builder().withMaxBytesToRewrite(0L).build());
          assertEquals(versionBefore, d3.version());
          assertEquals(0L, zeroBudget.getObjectsEvacuated());
          assertEquals(0L, zeroBudget.getLiveBytesRewritten());

          PackEvacuationMetrics partial =
              d3.evacuateBlobPacks(
                  PackEvacuationOptions.builder().withMaxBytesToRewrite(200L).build());
          assertEquals(1L, partial.getObjectsEvacuated());
          assertEquals(200L, partial.getLiveBytesRewritten());
        }
      }
    }
  }

  @Test
  public void testColumnFiltering(@TempDir Path tempDir) throws Exception {
    Path datasetPath = tempDir.resolve("column_evac");
    String uri = datasetPath.toString();
    List<String> cols = Arrays.asList("col_a", "col_b");
    Map<String, Long> packThresholds = new HashMap<>();
    packThresholds.put("col_a", 10_000L);
    packThresholds.put("col_b", 20_000L);
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset =
            createManagedBlobDataset(
                allocator, uri, 0, 10, cols, packThresholds, Collections.emptyMap())) {
      Set<Path> packsBefore = listBlobFiles(datasetPath);
      assertEquals(2, packsBefore.size());
      agePacksForCleanup(packsBefore);
      dataset.delete("id < 6");

      PackEvacuationMetrics onlyA =
          dataset.evacuateBlobPacks(
              PackEvacuationOptions.builder()
                  .withColumns(Collections.singletonList("col_a"))
                  .build());
      assertEquals(1L, onlyA.getObjectsEvacuated());
      assertEquals(1L, onlyA.getPacksWritten());
      dataset.expireVersions(
          ExpireVersionsPolicy.builder().withBeforeVersion(dataset.version()).build());
      dataset.cleanupWithPolicy(
          CleanupPolicy.builder()
              .withBeforeVersion(dataset.version())
              .withDeleteUnverified(true)
              .build());
      Set<Path> packsAfterA = listBlobFiles(datasetPath);
      assertEquals(2, packsAfterA.size());
      assertEquals(1L, packsAfterA.stream().filter(packsBefore::contains).count());

      PackEvacuationMetrics onlyB =
          dataset.evacuateBlobPacks(
              PackEvacuationOptions.builder()
                  .withColumns(Collections.singletonList("col_b"))
                  .build());
      assertEquals(1L, onlyB.getObjectsEvacuated());
      assertEquals(1L, onlyB.getPacksWritten());
      dataset.expireVersions(
          ExpireVersionsPolicy.builder().withBeforeVersion(dataset.version()).build());
      dataset.cleanupWithPolicy(
          CleanupPolicy.builder()
              .withBeforeVersion(dataset.version())
              .withDeleteUnverified(true)
              .build());
      Set<Path> packsAfterB = listBlobFiles(datasetPath);
      assertEquals(2, packsAfterB.size());
      assertTrue(packsAfterB.stream().noneMatch(packsBefore::contains));
    }
  }

  @Test
  public void testInvalidOptionsAndNonManagedTable(@TempDir Path tempDir) {
    Path datasetPath = tempDir.resolve("invalid_evac");
    String uri = datasetPath.toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset =
            createManagedBlobDataset(
                allocator, uri, 0, 10, Collections.singletonList("blob"), Collections.emptyMap())) {
      assertThrows(NullPointerException.class, () -> dataset.evacuateBlobPacks(null));
      assertThrows(
          NullPointerException.class, () -> PackEvacuationOptions.builder().withColumns(null));
      assertThrows(
          IllegalArgumentException.class,
          () -> PackEvacuationOptions.builder().withColumns(Arrays.asList("a", null)));
      assertThrows(
          IllegalArgumentException.class,
          () -> PackEvacuationOptions.builder().withMaxBytesToRewrite(-1L));

      dataset.delete("id < 6");
      long versionBefore = dataset.version();
      try (Dataset concurrent = Dataset.open().allocator(allocator).uri(uri).build()) {
        concurrent.delete("id = 6");
      }

      for (double badDead : new double[] {-0.1, 1.1, Double.NaN, Double.POSITIVE_INFINITY}) {
        assertThrows(
            IllegalArgumentException.class,
            () ->
                dataset.evacuateBlobPacks(
                    PackEvacuationOptions.builder().withMinDeadBytesRatio(badDead).build()));
      }
      for (double badReclaim : new double[] {-0.1, Double.NaN, Double.POSITIVE_INFINITY}) {
        assertThrows(
            IllegalArgumentException.class,
            () ->
                dataset.evacuateBlobPacks(
                    PackEvacuationOptions.builder()
                        .withMinReclaimToRewriteRatio(badReclaim)
                        .build()));
      }
      assertThrows(
          IllegalArgumentException.class,
          () ->
              dataset.evacuateBlobPacks(
                  PackEvacuationOptions.builder()
                      .withColumns(Collections.singletonList("missing"))
                      .build()));
      assertThrows(
          IllegalArgumentException.class,
          () ->
              dataset.evacuateBlobPacks(
                  PackEvacuationOptions.builder()
                      .withColumns(Collections.singletonList("id"))
                      .build()));
      assertEquals(versionBefore, dataset.version());
    }

    Path unmanagedPath = tempDir.resolve("unmanaged_evac");
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset unmanaged =
            createManagedBlobDataset(
                allocator,
                unmanagedPath.toString(),
                0,
                4,
                Collections.singletonList("blob"),
                Collections.singletonMap("lance.blob.managed", "false"))) {
      assertThrows(IllegalArgumentException.class, unmanaged::evacuateBlobPacks);
    }
  }

  @Test
  public void testClosedDatasetRejected(@TempDir Path tempDir) {
    Path datasetPath = tempDir.resolve("closed_evac");
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      Dataset dataset =
          createManagedBlobDataset(
              allocator,
              datasetPath.toString(),
              0,
              4,
              Collections.singletonList("blob"),
              Collections.emptyMap());
      dataset.close();

      IllegalArgumentException err1 =
          assertThrows(IllegalArgumentException.class, dataset::evacuateBlobPacks);
      assertTrue(err1.getMessage().contains("Dataset is closed"));

      IllegalArgumentException err2 =
          assertThrows(
              IllegalArgumentException.class,
              () -> dataset.evacuateBlobPacks(PackEvacuationOptions.builder().build()));
      assertTrue(err2.getMessage().contains("Dataset is closed"));
    }
  }

  @Test
  public void testOptionsAndMetricsValueSemantics() {
    PackEvacuationOptions defaults = PackEvacuationOptions.builder().build();
    assertTrue(defaults.getColumns().isEmpty());
    assertTrue(defaults.getMinDeadBytesRatio().isEmpty());
    assertTrue(defaults.getMinReclaimToRewriteRatio().isEmpty());
    assertTrue(defaults.getMaxBytesToRewrite().isEmpty());
    assertTrue(defaults.getForce().isEmpty());

    List<String> mutable = new ArrayList<>(Collections.singletonList("blob"));
    PackEvacuationOptions opts1 =
        PackEvacuationOptions.builder()
            .withColumns(mutable)
            .withMinDeadBytesRatio(0.4)
            .withMinReclaimToRewriteRatio(0.6)
            .withMaxBytesToRewrite(1024L)
            .withForce(true)
            .build();
    mutable.add("other");
    assertEquals(Collections.singletonList("blob"), opts1.getColumns());

    PackEvacuationOptions opts2 =
        PackEvacuationOptions.builder()
            .withColumns(Collections.singletonList("blob"))
            .withMinDeadBytesRatio(0.4)
            .withMinReclaimToRewriteRatio(0.6)
            .withMaxBytesToRewrite(1024L)
            .withForce(true)
            .build();
    assertEquals(opts1, opts2);
    assertEquals(opts1.hashCode(), opts2.hashCode());
    assertNotEquals(opts1, defaults);
    assertTrue(opts1.toString().contains("PackEvacuationOptions"));

    PackEvacuationMetrics m1 = new PackEvacuationMetrics(1, 2, 300, 700, 1);
    PackEvacuationMetrics m2 = new PackEvacuationMetrics(1, 2, 300, 700, 1);
    PackEvacuationMetrics m3 = new PackEvacuationMetrics(0, 0, 0, 0, 0);
    assertEquals(m1, m2);
    assertEquals(m1.hashCode(), m2.hashCode());
    assertNotEquals(m1, m3);
    assertTrue(m1.toString().contains("PackEvacuationMetrics"));
  }
}
