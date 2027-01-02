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

import org.lance.compaction.Compaction;
import org.lance.compaction.CompactionGroup;
import org.lance.compaction.CompactionMetrics;
import org.lance.compaction.CompactionMode;
import org.lance.compaction.CompactionOptions;
import org.lance.compaction.CompactionPlan;
import org.lance.compaction.CompactionScope;
import org.lance.compaction.CompactionTask;
import org.lance.compaction.CompactionTaskKind;
import org.lance.compaction.RewriteResult;
import org.lance.compaction.SourceBudgetMode;
import org.lance.compaction.TaskData;
import org.lance.file.LanceFileReader;
import org.lance.operation.ReserveFragments;
import org.lance.operation.UpdateConfig;
import org.lance.schema.SqlExpressions;

import com.google.protobuf.CodedInputStream;
import com.google.protobuf.WireFormat;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Add test for distributed compaction. */
public class CompactionTest {
  @ParameterizedTest
  @CsvSource({
    "false, -1, 1",
    "false, 0, 8",
    "false, 1024, 8",
    "true, -1, 1",
    "true, 0, 8",
    "true, 1024, 8"
  })
  public void testDataCacheBytes(
      boolean distributed, long dataCacheBytes, int expectedPages, @TempDir Path tempDir)
      throws Exception {
    Path datasetPath = tempDir.resolve("cache");
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture =
          new TestUtils.SimpleTestDataset(allocator, datasetPath.toString());
      fixture
          .createDatasetWithWriteParams(
              new WriteParams.Builder().withDataStorageVersion("2.2").build())
          .close();
      WriteParams writeParams = new WriteParams.Builder().withDataStorageVersion("2.2").build();
      List<FragmentMetadata> fragments =
          new ArrayList<>(fixture.createNewFragment(1024, writeParams));
      fragments.addAll(fixture.createNewFragment(1024, writeParams));
      try (Dataset dataset =
          Dataset.commit(
              allocator,
              datasetPath.toString(),
              new FragmentOperation.Append(fragments),
              Optional.of(1L))) {
        assertEquals(2, dataset.getFragments().size());
        CompactionOptions.Builder builder =
            CompactionOptions.builder()
                .withTargetRowsPerFragment(2048)
                .withBatchSize(256)
                .withCompactionMode(CompactionMode.REENCODE);
        // -1 in this test matrix denotes an omitted option.
        Optional<Long> expectedCacheBytes = Optional.empty();
        if (dataCacheBytes >= 0) {
          builder.withDataCacheBytes(dataCacheBytes);
          expectedCacheBytes = Optional.of(dataCacheBytes);
        }
        CompactionOptions options = serializeAndDeserialize(builder.build());
        assertEquals(expectedCacheBytes, options.getDataCacheBytes());
        if (distributed) {
          CompactionPlan plan = Compaction.planCompaction(dataset, options);
          assertEquals(expectedCacheBytes, plan.getCompactionOptions().getDataCacheBytes());
          assertEquals(1, plan.getCompactionTasks().size());
          CompactionTask task = serializeAndDeserialize(plan.getCompactionTasks().get(0));
          assertEquals(expectedCacheBytes, task.getCompactionOptions().getDataCacheBytes());
          RewriteResult result = task.execute(dataset);
          Compaction.commitCompaction(
              dataset, Collections.singletonList(result), plan.getCompactionOptions());
          dataset.checkoutLatest();
        } else {
          dataset.compact(options);
        }
        assertEquals(1, dataset.getFragments().size());
        String file = dataset.getFragments().get(0).metadata().getFiles().get(0).getPath();
        Path filePath = datasetPath.resolve("data").resolve(file);
        // Each 256-row Int32 batch exceeds half of the 1 KiB budget shared by two columns.
        assertEquals(expectedPages, countFirstColumnPages(filePath));
        try (LanceFileReader reader = LanceFileReader.open(filePath.toString(), allocator);
            ArrowReader batches = reader.readAll(null, null, 256)) {
          assertEquals(fixture.getSchema(), reader.schema());
          int row = 0;
          while (batches.loadNextBatch()) {
            VectorSchemaRoot root = batches.getVectorSchemaRoot();
            IntVector ids = (IntVector) root.getVector("id");
            VarCharVector names = (VarCharVector) root.getVector("name");
            for (int i = 0; i < root.getRowCount(); i++, row++) {
              assertEquals(row % 1024, ids.get(i));
              assertEquals("Person " + row % 1024, names.getObject(i).toString());
            }
          }
          assertEquals(2048, row);
        }
      }
    }
  }

  private static int countFirstColumnPages(Path filePath) throws IOException {
    // Java has no page metadata API. Read the v2.2 CMO table and ColumnMetadata.pages
    // (field 2 in protos/file2.proto), using the existing protobuf dependency.
    byte[] bytes = Files.readAllBytes(filePath);
    ByteBuffer footer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
    int footerStart = bytes.length - 40;
    assertEquals(2, footer.getShort(footerStart + 32));
    assertEquals(2, footer.getShort(footerStart + 34));
    int offsetsStart = Math.toIntExact(footer.getLong(footerStart + 8));
    int columnStart = Math.toIntExact(footer.getLong(offsetsStart));
    int columnLength = Math.toIntExact(footer.getLong(offsetsStart + 8));
    CodedInputStream metadata = CodedInputStream.newInstance(bytes, columnStart, columnLength);
    int pages = 0;
    for (int tag = metadata.readTag(); tag != 0; tag = metadata.readTag()) {
      if (WireFormat.getTagFieldNumber(tag) == 2
          && WireFormat.getTagWireType(tag) == WireFormat.WIRETYPE_LENGTH_DELIMITED) {
        pages++;
      }
      assertTrue(metadata.skipField(tag));
    }
    return pages;
  }

  @Test
  public void testNegativeDataCacheBytes(@TempDir Path tempDir) throws Exception {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture =
          new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("negative").toString());
      fixture.createEmptyDataset().close();
      fixture.write(1, 2).close();
      try (Dataset dataset = fixture.write(2, 2)) {
        CompactionOptions options = CompactionOptions.builder().withDataCacheBytes(-1).build();
        assertTrue(
            assertThrows(IllegalArgumentException.class, () -> dataset.compact(options))
                .getMessage()
                .contains("data_cache_bytes"));
        assertTrue(
            assertThrows(
                    IllegalArgumentException.class,
                    () -> Compaction.planCompaction(dataset, options))
                .getMessage()
                .contains("data_cache_bytes"));
        CompactionTask planned =
            Compaction.planCompaction(dataset, CompactionOptions.builder().build())
                .getCompactionTasks()
                .get(0);
        CompactionTask invalid =
            new CompactionTask(planned.getTaskData(), planned.getReadVersion(), options);
        assertTrue(
            assertThrows(IllegalArgumentException.class, () -> invalid.execute(dataset))
                .getMessage()
                .contains("data_cache_bytes"));
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  public void testIoBufferSize(boolean distributed, @TempDir Path tempDir) throws Exception {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture =
          new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("io_buffer").toString());
      fixture.createEmptyDataset().close();
      fixture.write(1, 10).close();
      try (Dataset dataset = fixture.write(2, 10)) {
        long ioBufferSize = 64L * 1024 * 1024;
        CompactionOptions options =
            serializeAndDeserialize(
                CompactionOptions.builder()
                    .withTargetRowsPerFragment(100)
                    .withIoBufferSize(ioBufferSize)
                    .build());
        assertEquals(Optional.of(ioBufferSize), options.getIoBufferSize());
        if (distributed) {
          CompactionPlan plan = Compaction.planCompaction(dataset, options);
          assertEquals(Optional.of(ioBufferSize), plan.getCompactionOptions().getIoBufferSize());
          CompactionTask task = serializeAndDeserialize(plan.getCompactionTasks().get(0));
          assertEquals(Optional.of(ioBufferSize), task.getCompactionOptions().getIoBufferSize());
          RewriteResult result = task.execute(dataset);
          Compaction.commitCompaction(
              dataset, Collections.singletonList(result), plan.getCompactionOptions());
          dataset.checkoutLatest();
        } else {
          dataset.compact(options);
        }
        assertEquals(1, dataset.getFragments().size());
        assertEquals(20, dataset.countRows());
      }
    }
  }

  @Test
  public void testNegativeIoBufferSize(@TempDir Path tempDir) {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture =
          new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("negative_io").toString());
      fixture.createEmptyDataset().close();
      fixture.write(1, 2).close();
      try (Dataset dataset = fixture.write(2, 2)) {
        CompactionOptions options = CompactionOptions.builder().withIoBufferSize(-1).build();
        assertTrue(
            assertThrows(IllegalArgumentException.class, () -> dataset.compact(options))
                .getMessage()
                .contains("io_buffer_size must be non-negative, got -1"));
      }
    }
  }

  @ParameterizedTest
  @EnumSource(DataStorageVersion.class)
  public void testBasicCompaction(DataStorageVersion version, @TempDir Path tempDir)
      throws Exception {
    String datasetPath = tempDir.resolve("test_dataset_for_compaction").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      testDataset.createEmptyDataset().close();

      // Step-1: write two fragments
      testDataset.write(1, 10).close();
      try (Dataset dataset = testDataset.write(2, 10)) {
        CompactionOptions compactionOptions =
            CompactionOptions.builder()
                .withTargetRowsPerFragment(100)
                .withMinBytesPerFile(1024 * 1024)
                .withNumThreads(1)
                .withMaxSourceRows(1000)
                .withMaxSourceBytes(10L * 1024 * 1024)
                .withSourceBudgetMode(SourceBudgetMode.SOFT)
                .withDataStorageVersion(version)
                .build();
        compactionOptions = serializeAndDeserialize(compactionOptions);
        assertEquals(Optional.of(1024L * 1024), compactionOptions.getMinBytesPerFile());
        assertEquals(
            Optional.of(version.toRustString()), compactionOptions.getDataStorageVersion());
        assertEquals(
            Optional.of(SourceBudgetMode.SOFT.getValue()), compactionOptions.getSourceBudgetMode());
        if (version == DataStorageVersion.LEGACY) {
          CompactionOptions legacyOptions = compactionOptions;
          IllegalArgumentException error =
              assertThrows(
                  IllegalArgumentException.class,
                  () -> Compaction.planCompaction(dataset, legacyOptions));
          assertTrue(error.getMessage().contains("V1 and V2"));
          return;
        }
        String exactVersion =
            version == DataStorageVersion.STABLE
                ? "2.2"
                : version == DataStorageVersion.NEXT ? "2.3" : version.toRustString();
        CompactionPlan compactionPlan = Compaction.planCompaction(dataset, compactionOptions);

        assertEquals(
            Optional.of(1024L * 1024), compactionPlan.getCompactionOptions().getMinBytesPerFile());

        // The source budgets are loose, so the plan is unaffected and the
        // options must survive the JNI round trip.
        assertEquals(Optional.of(1000L), compactionPlan.getCompactionOptions().getMaxSourceRows());
        assertEquals(
            Optional.of(10L * 1024 * 1024),
            compactionPlan.getCompactionOptions().getMaxSourceBytes());
        assertEquals(
            Optional.of(exactVersion),
            compactionPlan.getCompactionOptions().getDataStorageVersion());
        assertEquals(
            Optional.of(SourceBudgetMode.SOFT.getValue()),
            compactionPlan.getCompactionOptions().getSourceBudgetMode());

        // will plan to compact two fragments into one.
        assertEquals(1, compactionPlan.getCompactionTasks().size());
        CompactionTask task = compactionPlan.getCompactionTasks().get(0);
        assertEquals(2, task.getTaskData().getFragments().size());

        // Step-2: individually execute single task

        // mock network transferring
        task = serializeAndDeserialize(task);
        RewriteResult result = task.execute(dataset);
        CompactionMetrics metrics = result.getMetrics();
        // remove previous fragments and add new single fragment
        assertEquals(2, metrics.getFragmentsRemoved());
        assertEquals(1, metrics.getFragmentsAdded());

        // Step-3: commit the RewriteResults

        // mock network transferring
        result = serializeAndDeserialize(result);
        result
            .getNewFragments()
            .forEach(
                fragment ->
                    fragment
                        .getFiles()
                        .forEach(
                            file ->
                                assertEquals(
                                    exactVersion,
                                    file.getFileMajorVersion()
                                        + "."
                                        + file.getFileMinorVersion())));
        CompactionMetrics ignored =
            Compaction.commitCompaction(
                dataset, Collections.singletonList(result), compactionPlan.getCompactionOptions());

        // checkout to the latest snapshot and verify row num and fragment num.
        dataset.checkoutLatest();
        assertEquals(1, dataset.getFragments().size());
        assertEquals(20, dataset.getFragments().get(0).countRows());
        dataset
            .getFragments()
            .forEach(
                fragment ->
                    fragment
                        .metadata()
                        .getFiles()
                        .forEach(
                            file ->
                                assertEquals(
                                    exactVersion,
                                    file.getFileMajorVersion()
                                        + "."
                                        + file.getFileMinorVersion())));
      }
    }
  }

  @Test
  public void testDeletionCompaction(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("test_dataset_for_compaction").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();

      // Step-1: write two fragments
      testDataset.write(1, 10).close();
      try (Dataset dataset = testDataset.write(2, 10)) {
        dataset.delete("_rowid <= 8");

        dataset.checkoutLatest();
        // still 2 fragments
        assertEquals(2, dataset.getFragments().size());

        CompactionOptions compactionOptions =
            CompactionOptions.builder()
                .withMaterializeDeletions(true)
                .withMaterializeDeletionsThreshold(0.5f)
                .withNumThreads(1)
                .build();
        CompactionPlan compactionPlan = Compaction.planCompaction(dataset, compactionOptions);

        assertEquals(1, compactionPlan.getCompactionTasks().size());

        CompactionTask task = compactionPlan.getCompactionTasks().get(0);

        task = serializeAndDeserialize(task);
        RewriteResult result = task.execute(dataset);
        assertEquals(2, result.getMetrics().getFragmentsRemoved());
        assertEquals(1, result.getMetrics().getFragmentsAdded());

        result = serializeAndDeserialize(result);
        CompactionMetrics ignored =
            Compaction.commitCompaction(
                dataset, Collections.singletonList(result), compactionPlan.getCompactionOptions());

        // checkout to the latest snapshot and verify row num and fragment num.
        dataset.checkoutLatest();
        assertEquals(1, dataset.getFragments().size());
        assertEquals(11, dataset.getFragments().get(0).countRows());
      }
    }
  }

  @Test
  public void testExcludedFragmentIds(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("test_excluded_fragment_ids").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      testDataset.write(1, 10).close();
      testDataset.write(2, 10).close();
      testDataset.write(3, 10).close();
      try (Dataset dataset = testDataset.write(4, 10)) {
        CompactionOptions options =
            CompactionOptions.builder()
                .withTargetRowsPerFragment(100)
                .withExcludedFragmentIds(Arrays.asList(1L, 1L, 999L))
                .build();

        CompactionPlan plan = Compaction.planCompaction(dataset, options);

        assertEquals(
            Arrays.asList(1L, 1L, 999L), plan.getCompactionOptions().getExcludedFragmentIds());
        assertEquals(1, plan.getCompactionTasks().size());
        assertEquals(2, plan.getCompactionTasks().get(0).getTaskData().getFragments().size());
        assertEquals(
            2, plan.getCompactionTasks().get(0).getTaskData().getFragments().get(0).getId());
        assertEquals(
            3, plan.getCompactionTasks().get(0).getTaskData().getFragments().get(1).getId());

        CompactionTask task = serializeAndDeserialize(plan.getCompactionTasks().get(0));
        assertEquals(
            Arrays.asList(1L, 1L, 999L), task.getCompactionOptions().getExcludedFragmentIds());
      }
    }
  }

  @ParameterizedTest
  @ValueSource(ints = {16_383, 16_384, 16_385})
  public void testExcludedFragmentIdsAcrossBatches(int size, @TempDir Path tempDir) {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset =
            new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("table").toString())
                .createEmptyDataset()) {
      List<Long> ids = new ArrayList<>(size);
      for (long i = 0; i < size; i++) {
        ids.add(0xFFFF_FFFFL - i);
      }
      CompactionOptions options = CompactionOptions.builder().withExcludedFragmentIds(ids).build();
      CompactionPlan plan = Compaction.planCompaction(dataset, options);
      assertEquals(ids, plan.getCompactionOptions().getExcludedFragmentIds());
    }
  }

  @Test
  public void testPlanCompactionGroups(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("test_plan_compaction_groups").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      try (Dataset first = testDataset.write(1, 10);
          Transaction reserve =
              new Transaction.Builder()
                  .readVersion(first.version())
                  .operation(ReserveFragments.builder().numFragments(Integer.MAX_VALUE).build())
                  .build();
          Dataset reserved = new CommitBuilder(first).execute(reserve)) {
        testDataset.write(reserved.version(), 10).close();
      }
      testDataset.write(4, 10).close();
      try (Dataset dataset = testDataset.write(5, 10)) {
        List<Fragment> fragments = dataset.getFragments();
        int second = fragments.get(1).metadata().getId();
        int third = fragments.get(2).metadata().getId();
        int fourth = fragments.get(3).metadata().getId();
        assertEquals(1L << 31, Integer.toUnsignedLong(second));
        CompactionOptions options =
            CompactionOptions.builder().withTargetRowsPerFragment(100).build();

        IllegalArgumentException refused =
            assertThrows(
                IllegalArgumentException.class,
                () ->
                    Compaction.planCompactionGroups(
                        dataset,
                        Arrays.asList(
                            new CompactionGroup(Collections.singletonList(0)),
                            new CompactionGroup(Arrays.asList(0, second))),
                        options));
        assertTrue(refused.getMessage().contains("more than one compaction group"));

        for (long invalidId : new long[] {-1L, 1L << 32}) {
          CompactionGroup invalidGroup =
              new CompactionGroup(Arrays.asList(0, third))
                  .withOutputProperties(invalidId, Map.of());
          IllegalArgumentException invalid =
              assertThrows(
                  IllegalArgumentException.class,
                  () -> Compaction.planCompactionGroups(dataset, List.of(invalidGroup), options));
          assertTrue(invalid.getMessage().contains("outside the unsigned 32-bit range"));
        }

        // Groups need not be adjacent, and fragments of different groups never share a task.
        CompactionPlan plan =
            Compaction.planCompactionGroups(
                dataset,
                Arrays.asList(
                    new CompactionGroup(Arrays.asList(0, third)),
                    new CompactionGroup(Arrays.asList(second, fourth))),
                options);
        List<List<Integer>> planned = new ArrayList<>();
        List<RewriteResult> results = new ArrayList<>();
        for (CompactionTask task : plan.getCompactionTasks()) {
          List<Integer> ids = new ArrayList<>();
          for (FragmentMetadata fragment : task.getTaskData().getFragments()) {
            ids.add(fragment.getId());
          }
          planned.add(ids);
          results.add(serializeAndDeserialize(task).execute(dataset));
        }
        assertEquals(
            Arrays.asList(Arrays.asList(0, third), Arrays.asList(second, fourth)), planned);

        Compaction.commitCompaction(dataset, results, plan.getCompactionOptions());
        dataset.checkoutLatest();
        assertEquals(2, dataset.getFragments().size());
        assertEquals(40, dataset.countRows());
      }
    }
  }

  @ParameterizedTest
  @CsvSource({"true, true", "true, false", "false, true"})
  public void testGroupedCompactionKeepsOutputProperties(
      boolean hasClusteringId, boolean hasMetadata, @TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("grouped_output_properties").toString();
    Long clusteringId = hasClusteringId ? 1L : null;
    Map<String, String> metadata = new HashMap<>();
    if (hasMetadata) {
      for (int i = 0; i < 128; i++) {
        metadata.put("region." + i, "west-🌍-" + i);
      }
    }
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture = new TestUtils.SimpleTestDataset(allocator, datasetPath);
      fixture.createEmptyDataset().close();
      fixture.write(1, 10).close();
      try (Dataset input = fixture.write(2, 10);
          Transaction update =
              new Transaction.Builder()
                  .readVersion(input.version())
                  .operation(UpdateConfig.builder().build())
                  .build();
          Dataset dataset =
              new CommitBuilder(input)
                  .clusteringDefinitions(
                      hasClusteringId
                          ? List.of(new ClusteringDefinition(1, List.of(0), "example.provider", 1))
                          : List.of())
                  .execute(update)) {
        CompactionOptions options =
            CompactionOptions.builder().withTargetRowsPerFragment(100).build();
        CompactionGroup group =
            new CompactionGroup(List.of(0, 1)).withOutputProperties(clusteringId, metadata);
        CompactionPlan plan = Compaction.planCompactionGroups(dataset, List.of(group), options);
        assertEquals(1, plan.getCompactionTasks().size());
        CompactionTask task = serializeAndDeserialize(plan.getCompactionTasks().get(0));
        assertEquals(clusteringId, task.getTaskData().getOutputClusteringId());
        assertEquals(metadata, task.getTaskData().getOutputMetadata());

        RewriteResult result = serializeAndDeserialize(task.execute(dataset));
        assertEquals(1, result.getNewFragments().size());
        assertEquals(clusteringId, result.getNewFragments().get(0).getClusteringId());
        assertEquals(metadata, result.getNewFragments().get(0).getMetadata());
        Compaction.commitCompaction(dataset, List.of(result), plan.getCompactionOptions());
      }
      try (Dataset reopened = Dataset.open(datasetPath, allocator)) {
        assertEquals(20, reopened.countRows());
        assertEquals(1, reopened.getFragments().size());
        FragmentMetadata fragment = reopened.getFragments().get(0).metadata();
        assertEquals(clusteringId, fragment.getClusteringId());
        assertEquals(metadata, fragment.getMetadata());
      }
    }
  }

  @ParameterizedTest
  @EnumSource(CompactionMode.class)
  public void testCompactionModeRoundTrip(CompactionMode mode, @TempDir Path tempDir)
      throws Exception {
    String datasetPath = tempDir.resolve("test_dataset_for_compaction").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();

      testDataset.write(1, 10).close();
      try (Dataset dataset = testDataset.write(2, 10)) {
        CompactionOptions compactionOptions =
            CompactionOptions.builder()
                .withTargetRowsPerFragment(100)
                .withNumThreads(1)
                .withCompactionMode(mode)
                .build();
        CompactionPlan compactionPlan = Compaction.planCompaction(dataset, compactionOptions);

        // The plan's options are rebuilt by the native layer; the mode must come
        // back as a CompactionMode enum, not a raw String.
        assertEquals(
            Optional.of(mode.getValue()),
            compactionPlan.getCompactionOptions().getCompactionMode());

        CompactionTask task = serializeAndDeserialize(compactionPlan.getCompactionTasks().get(0));
        RewriteResult result = task.execute(dataset);
        assertEquals(2, result.getMetrics().getFragmentsRemoved());
        assertEquals(1, result.getMetrics().getFragmentsAdded());
      }
    }
  }

  @Test
  public void testRepackColumns(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("test_repack_columns").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      testDataset.write(1, 10).close();
      try (Dataset dataset = testDataset.write(2, 10)) {
        dataset.addColumns(
            new SqlExpressions.Builder().withExpression("double_id", "id * 2").build(),
            Optional.empty());
        assertEquals(2, dataset.getFragments().get(0).metadata().getFiles().size());
        ColumnLayoutStatistics layout = dataset.getColumnLayoutStatistics();
        assertEquals(2, layout.size());
        assertArrayEquals(new long[] {0, 1}, layout.getFragmentIds());
        assertArrayEquals(new int[] {2, 2}, layout.getLiveFileCounts());
        assertArrayEquals(new int[] {2, 1}, layout.getFieldsPerFile()[0]);
        assertEquals(2, layout.getFileSizes()[0].length);
        assertTrue(layout.getFileSizes()[0][0] > 0);
        assertArrayEquals(new double[] {0.0, 0.0}, layout.getDeadSlotRatios());
        assertArrayEquals(new int[] {0, 0}, layout.getOverlayCounts());

        CompactionOptions options =
            CompactionOptions.builder()
                .withMaxDataFilesPerFragment(1)
                .withScope(CompactionScope.REPACK_COLUMNS)
                .build();
        CompactionPlan plan = Compaction.planCompaction(dataset, options);
        assertEquals(Optional.of(1L), plan.getCompactionOptions().getMaxDataFilesPerFragment());
        assertEquals(
            Optional.of(CompactionScope.REPACK_COLUMNS.getValue()),
            plan.getCompactionOptions().getScope());
        assertEquals(2, plan.getCompactionTasks().size());

        List<RewriteResult> results = new ArrayList<>();
        for (CompactionTask task : plan.getCompactionTasks()) {
          task = serializeAndDeserialize(task);
          assertEquals(CompactionTaskKind.REPACK_COLUMNS, task.getTaskData().getKind());
          assertEquals(
              Collections.singletonList(Arrays.asList(0, 1, 2)),
              task.getTaskData().getRepackFiles());
          RewriteResult result = serializeAndDeserialize(task.execute(dataset));
          assertEquals(1, result.getRepackedFiles().size());
          results.add(result);
        }
        Compaction.commitCompaction(dataset, results, plan.getCompactionOptions());

        dataset.checkoutLatest();
        assertEquals(2, dataset.getFragments().size());
        for (Fragment fragment : dataset.getFragments()) {
          assertEquals(1, fragment.metadata().getFiles().size());
        }
        ColumnLayoutStatistics repacked = dataset.getColumnLayoutStatistics();
        assertArrayEquals(new int[] {1, 1}, repacked.getLiveFileCounts());
        assertArrayEquals(new int[] {3}, repacked.getFieldsPerFile()[0]);
      }
    }
  }

  /**
   * A TaskData and a RewriteResult serialized by the classes as they were before the repack fields
   * were added (TaskData with no fragments; RewriteResult with metrics 1/2/3/4, no fragments, read
   * version 7 and no row addresses).
   */
  private static final String PRE_REPACK_TASK_DATA_BASE64 =
      "rO0ABXNyAB1vcmcubGFuY2UuY29tcGFjdGlvbi5UYXNrRGF0Ybw2TJq93F8EAgABTAAJZnJhZ21lbnRzdAAQTGphdmEv"
          + "dXRpbC9MaXN0O3hwc3IAE2phdmEudXRpbC5BcnJheUxpc3R4gdIdmcdhnQMAAUkABHNpemV4cAAAAAB3BAAAAAB4";

  private static final String PRE_REPACK_REWRITE_RESULT_BASE64 =
      "rO0ABXNyACJvcmcubGFuY2UuY29tcGFjdGlvbi5SZXdyaXRlUmVzdWx0Pnmr3WCAdsoCAAVKAAtyZWFkVmVyc2lvbk"
          + "wAB21ldHJpY3N0AChMb3JnL2xhbmNlL2NvbXBhY3Rpb24vQ29tcGFjdGlvbk1ldHJpY3M7TAAMbmV3RnJhZ21lbnRz"
          + "dAAQTGphdmEvdXRpbC9MaXN0O0wAEW9yaWdpbmFsRnJhZ21lbnRzcQB+AAJbAAhyb3dBZGRyc3QAAltCeHAAAAAAAA"
          + "AAB3NyACZvcmcubGFuY2UuY29tcGFjdGlvbi5Db21wYWN0aW9uTWV0cmljc+SyuONVONrVAgAESgAKZmlsZXNBZGRl"
          + "ZEoADGZpbGVzUmVtb3ZlZEoADmZyYWdtZW50c0FkZGVkSgAQZnJhZ21lbnRzUmVtb3ZlZHhwAAAAAAAAAAQAAAAAAA"
          + "AAAwAAAAAAAAACAAAAAAAAAAFzcgATamF2YS51dGlsLkFycmF5TGlzdHiB0h2Zx2GdAwABSQAEc2l6ZXhwAAAAAHcE"
          + "AAAAAHhzcQB+AAcAAAAAdwQAAAAAeHA=";

  @Test
  public void testDeserializeTaskAndResultFromOlderVersion() throws Exception {
    TaskData task = deserialize(PRE_REPACK_TASK_DATA_BASE64);
    assertEquals(Collections.emptyList(), task.getFragments());
    assertNull(task.getRepackFiles(), "an older task reads as a fragment rewrite");
    assertEquals(CompactionTaskKind.REWRITE_FRAGMENTS, task.getKind());
    assertNull(task.getOutputClusteringId());
    assertEquals(Map.of(), task.getOutputMetadata());

    RewriteResult result = deserialize(PRE_REPACK_REWRITE_RESULT_BASE64);
    assertEquals(7L, result.getReadVersion());
    assertEquals(1L, result.getMetrics().getFragmentsRemoved());
    assertEquals(4L, result.getMetrics().getFilesAdded());
    assertNull(result.getRepackedFragmentId());
    assertNull(result.getRepackedFiles(), "an older result reads as a fragment rewrite");
  }

  @SuppressWarnings("unchecked")
  private static <T> T deserialize(String base64) throws IOException, ClassNotFoundException {
    byte[] serialized = Base64.getDecoder().decode(base64);
    try (ObjectInputStream in = new ObjectInputStream(new ByteArrayInputStream(serialized))) {
      return (T) in.readObject();
    }
  }

  /**
   * A serialized CompactionOptions produced by the class as it existed before maxSourceRows and
   * maxSourceBytes were added (no declared serialVersionUID, stream ends after maxSourceFragments),
   * built with targetRowsPerFragment=1024, materializeDeletions=true,
   * compactionMode=TRY_BINARY_COPY, maxSourceFragments=4.
   */
  private static final String PRE_SOURCE_BUDGET_OPTIONS_BASE64 =
      "rO0ABXNyACZvcmcubGFuY2UuY29tcGFjdGlvbi5Db21wYWN0aW9uT3B0aW9ucys6bRwua1fWAwALTAAJYmF0Y2hTaXpl"
          + "dAAUTGphdmEvdXRpbC9PcHRpb25hbDtMABhiaW5hcnlDb3B5UmVhZEJhdGNoQnl0ZXNxAH4AAUwADmNvbXBhY3Rpb25N"
          + "b2RlcQB+AAFMAA9kZWZlckluZGV4UmVtYXBxAH4AAUwAFG1hdGVyaWFsaXplRGVsZXRpb25zcQB+AAFMAB1tYXRlcmlh"
          + "bGl6ZURlbGV0aW9uc1RocmVzaG9sZHEAfgABTAAPbWF4Qnl0ZXNQZXJGaWxlcQB+AAFMAA9tYXhSb3dzUGVyR3JvdXBx"
          + "AH4AAUwAEm1heFNvdXJjZUZyYWdtZW50c3EAfgABTAAKbnVtVGhyZWFkc3EAfgABTAAVdGFyZ2V0Um93c1BlckZyYWdt"
          + "ZW50cQB+AAF4cHNyAA5qYXZhLmxhbmcuTG9uZzuL5JDMjyPfAgABSgAFdmFsdWV4cgAQamF2YS5sYW5nLk51bWJlcoas"
          + "lR0LlOCLAgAAeHAAAAAAAAAEAHBwc3IAEWphdmEubGFuZy5Cb29sZWFuzSBygNWc+u4CAAFaAAV2YWx1ZXhwAXBwcHB0"
          + "AA90cnlfYmluYXJ5X2NvcHlwc3EAfgADAAAAAAAAAAR4";

  @Test
  public void testDeserializeOptionsFromOlderVersion() throws Exception {
    byte[] serialized = Base64.getDecoder().decode(PRE_SOURCE_BUDGET_OPTIONS_BASE64);
    CompactionOptions options;
    try (ObjectInputStream in = new ObjectInputStream(new ByteArrayInputStream(serialized))) {
      options = (CompactionOptions) in.readObject();
    }
    assertEquals(Optional.of(1024L), options.getTargetRowsPerFragment());
    assertEquals(Optional.of(true), options.getMaterializeDeletions());
    assertEquals(
        Optional.of(CompactionMode.TRY_BINARY_COPY.getValue()), options.getCompactionMode());
    assertEquals(Optional.of(4L), options.getMaxSourceFragments());
    assertEquals(Optional.empty(), options.getMinBytesPerFile());
    // Fields absent from the old stream deserialize as unset.
    assertEquals(Optional.empty(), options.getMaxSourceRows());
    assertEquals(Optional.empty(), options.getMaxSourceBytes());
    assertEquals(Collections.emptyList(), options.getExcludedFragmentIds());
    assertEquals(Optional.empty(), options.getDataStorageVersion());
    assertEquals(Optional.empty(), options.getSourceBudgetMode());
    assertEquals(Optional.empty(), options.getDataCacheBytes());
  }

  @Test
  public void testUnknownDataStorageVersion() {
    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class, () -> DataStorageVersion.fromRustString("unknown"));
    assertEquals("Unknown data storage version: unknown", error.getMessage());
  }

  @Test
  public void testMinBytesPerFile(@TempDir Path tempDir) throws Exception {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture =
          new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("threshold").toString());
      fixture.createEmptyDataset().close();
      fixture.write(1, 10).close();
      try (Dataset dataset = fixture.write(2, 10)) {
        for (long bytes : new long[] {0, -1, 1024 * 1024 + 1}) {
          CompactionOptions invalid =
              CompactionOptions.builder()
                  .withMaxBytesPerFile(1024 * 1024)
                  .withMinBytesPerFile(bytes)
                  .build();
          assertTrue(
              assertThrows(
                      IllegalArgumentException.class,
                      () -> Compaction.planCompaction(dataset, invalid))
                  .getMessage()
                  .contains("min_bytes_per_file"));
          assertTrue(
              assertThrows(IllegalArgumentException.class, () -> dataset.compact(invalid))
                  .getMessage()
                  .contains("min_bytes_per_file"));
        }
        CompactionOptions skip =
            CompactionOptions.builder()
                .withMaxBytesPerFile(1024 * 1024)
                .withMinBytesPerFile(1)
                .build();
        assertTrue(Compaction.planCompaction(dataset, skip).getCompactionTasks().isEmpty());
        long version = dataset.version();
        dataset.compact(skip);
        assertEquals(version, dataset.version());
        CompactionOptions compact =
            CompactionOptions.builder()
                .withMaxBytesPerFile(1024 * 1024)
                .withMinBytesPerFile(1024 * 1024)
                .build();
        assertEquals(1, Compaction.planCompaction(dataset, compact).getCompactionTasks().size());
        dataset.compact(compact);
        assertEquals(1, dataset.getFragments().size());
      }
    }
  }

  private static <T> T serializeAndDeserialize(T object)
      throws IOException, ClassNotFoundException {
    ByteArrayOutputStream outputStream = new ByteArrayOutputStream();
    try (ObjectOutputStream out = new ObjectOutputStream(outputStream)) {
      out.writeObject(object);
    }
    byte[] serialized = outputStream.toByteArray();
    ByteArrayInputStream inputStream = new ByteArrayInputStream(serialized);
    try (ObjectInputStream in = new ObjectInputStream(inputStream)) {
      @SuppressWarnings("unchecked")
      T deserialized = (T) in.readObject();
      return deserialized;
    }
  }
}
