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
import org.lance.compaction.CompactionOptions;
import org.lance.file.FileWriteOptions;
import org.lance.file.LanceFileReader;
import org.lance.fragment.DataFile;
import org.lance.fragment.DeletionFile;
import org.lance.fragment.FragmentMergeResult;
import org.lance.fragment.FragmentUpdateResult;
import org.lance.index.Index;
import org.lance.index.IndexCriteria;
import org.lance.index.IndexDescription;
import org.lance.index.IndexFragmentCoverage;
import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexScanCoverage;
import org.lance.index.IndexScanFtsStatistics;
import org.lance.index.IndexScanStatistics;
import org.lance.index.IndexScanStatisticsOptions;
import org.lance.index.IndexSegmentStatistics;
import org.lance.index.IndexType;
import org.lance.index.OptimizeOptions;
import org.lance.index.PrewarmOptions;
import org.lance.index.scalar.BTreeIndexParams;
import org.lance.index.scalar.InvertedIndexParams;
import org.lance.index.scalar.NGramIndexParams;
import org.lance.index.scalar.ScalarIndexParams;
import org.lance.ipc.AggregateSplitPlan;
import org.lance.ipc.AsyncScanner;
import org.lance.ipc.FragmentSlice;
import org.lance.ipc.LanceScanner;
import org.lance.ipc.ScanOptions;
import org.lance.ipc.SplitOptions;
import org.lance.merge.MergeInsertParams;
import org.lance.merge.UncommittedMergeInsertResult;
import org.lance.operation.Append;
import org.lance.operation.Merge;
import org.lance.operation.Overwrite;
import org.lance.operation.Project;
import org.lance.operation.ReserveFragments;
import org.lance.operation.Update;
import org.lance.operation.UpdateConfig;
import org.lance.operation.UpdateMap;
import org.lance.schema.BatchUdf;
import org.lance.schema.ColumnAlteration;
import org.lance.schema.LanceField;
import org.lance.schema.LanceSchema;
import org.lance.schema.SqlExpressions;
import org.lance.util.JsonUtils;

import com.sun.net.httpserver.HttpServer;
import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.DecimalVector;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.LargeVarBinaryVector;
import org.apache.arrow.vector.SmallIntVector;
import org.apache.arrow.vector.UInt1Vector;
import org.apache.arrow.vector.UInt8Vector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.complex.ListVector;
import org.apache.arrow.vector.complex.StructVector;
import org.apache.arrow.vector.dictionary.Dictionary;
import org.apache.arrow.vector.dictionary.DictionaryProvider;
import org.apache.arrow.vector.extension.OpaqueType;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.DictionaryEncoding;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.apache.arrow.vector.util.DictionaryUtility;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.io.UncheckedIOException;
import java.math.BigDecimal;
import java.net.InetSocketAddress;
import java.net.URISyntaxException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.ClosedChannelException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Clock;
import java.time.Instant;
import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.TreeMap;
import java.util.UUID;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

public class DatasetTest {
  private static Dataset dataset;

  @BeforeAll
  static void setup() {}

  @AfterAll
  static void tearDown() {
    // Cleanup resources used by the tests
    if (dataset != null) {
      dataset.close();
    }
  }

  @Test
  void testFragmentPlanningStatistics(@TempDir Path tempDir) throws Exception {
    try (RootAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset fixture =
          new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("planning_stats").toString());
      try (Dataset empty = fixture.createEmptyDataset()) {
        FragmentPlanningStatistics planning = empty.getFragmentPlanningStatistics();
        assertEquals(0, planning.getFragmentStatistics().size());
        assertEquals(0, planning.getPhysicalRowCounts().length);
        assertEquals(0, planning.getDataFileSizes().length);
        assertEquals(0, planning.getRowSplitSupported().length);
      }
      try (Dataset first = fixture.write(1, 3)) {
        assertEquals(3, first.countRows());
      }
      try (Dataset dataset = fixture.write(2, 4)) {
        dataset.delete("id = 0");
        FragmentPlanningStatistics planning = dataset.getFragmentPlanningStatistics();
        FragmentStatistics statistics = planning.getFragmentStatistics();
        FragmentStatistics basic = dataset.getFragmentStatistics();
        assertArrayEquals(basic.getIds(), statistics.getIds());
        assertArrayEquals(basic.getRowCounts(), statistics.getRowCounts());
        assertArrayEquals(basic.getDataFileNums(), statistics.getDataFileNums());
        assertArrayEquals(new long[] {2, 3}, statistics.getRowCounts());
        assertArrayEquals(new long[] {3, 4}, planning.getPhysicalRowCounts());
        assertArrayEquals(new boolean[] {true, true}, planning.getRowSplitSupported());
        long[] fileSizes =
            dataset.getFragments().stream()
                .mapToLong(
                    f ->
                        f.metadata().getFiles().stream()
                            .mapToLong(DataFile::getFileSizeBytes)
                            .sum())
                .toArray();
        assertArrayEquals(fileSizes, planning.getDataFileSizes());

        FragmentSlice slice =
            new FragmentSlice(statistics.getIds()[0], 0, planning.getPhysicalRowCounts()[0]);
        ScanOptions scanOptions = new ScanOptions.Builder().fragmentSlices(List.of(slice)).build();
        try (LanceScanner scanner = dataset.newScan(scanOptions);
            ArrowReader reader = scanner.scanBatches()) {
          assertTrue(reader.loadNextBatch());
          assertEquals(2, reader.getVectorSchemaRoot().getRowCount());
          assertFalse(reader.loadNextBatch());
        }
      }
    }
  }

  @Test
  void testFragmentPlanningStatisticsAcrossChunks(@TempDir Path tempDir) {
    String path = tempDir.resolve("many_fragments").toString();
    try (RootAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset fixture = new TestUtils.SimpleTestDataset(allocator, path);
      fixture.createEmptyDataset().close();
      FragmentMetadata first = fixture.createNewFragment(1);
      FragmentMetadata last = fixture.createNewFragment(2);
      // Span two native chunks without writing thousands of separate data files.
      List<FragmentMetadata> fragments = new ArrayList<>(Collections.nCopies(4096, first));
      fragments.add(last);
      FragmentOperation.Append append = new FragmentOperation.Append(fragments);
      try (Dataset dataset = Dataset.commit(allocator, path, append, Optional.of(1L))) {
        FragmentPlanningStatistics planning = dataset.getFragmentPlanningStatistics();
        FragmentStatistics statistics = planning.getFragmentStatistics();
        assertEquals(4097, statistics.size());
        for (int i = 0; i < statistics.size(); i++) {
          FragmentMetadata expected = i == 4096 ? last : first;
          assertEquals(i, statistics.getIds()[i]);
          assertEquals(expected.getNumRows(), statistics.getRowCounts()[i]);
          assertEquals(1, statistics.getDataFileNums()[i]);
          assertEquals(expected.getPhysicalRows(), planning.getPhysicalRowCounts()[i]);
          assertEquals(
              expected.getFiles().get(0).getFileSizeBytes().longValue(),
              planning.getDataFileSizes()[i]);
          assertTrue(planning.getRowSplitSupported()[i]);
        }
      }
    }
  }

  @Test
  void testHistoricalFragmentPlanningStatistics() {
    Path path = Path.of("..", "test_data", "v0.7.5", "with_deletions").toAbsolutePath();
    try (RootAllocator allocator = new RootAllocator();
        Dataset historical = Dataset.open(path.toString(), allocator)) {
      FragmentPlanningStatistics planning = historical.getFragmentPlanningStatistics();
      assertArrayEquals(new long[] {-1}, planning.getPhysicalRowCounts());
      assertArrayEquals(new long[] {-1}, planning.getDataFileSizes());
      assertArrayEquals(new boolean[] {false}, planning.getRowSplitSupported());
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"wrong_data_version_can_fix.lance", "wrong_data_version_no_fix.lance"})
  void testLegacyManifestWithV2DataFilesDoesNotAdvertiseRowSplits(String name) {
    Path path = Path.of("..", "test_data", "v0.16.0", name).toAbsolutePath();
    try (RootAllocator allocator = new RootAllocator();
        Dataset historical = Dataset.open(path.toString(), allocator)) {
      FragmentPlanningStatistics planning = historical.getFragmentPlanningStatistics();
      int fragmentCount = planning.getFragmentStatistics().size();
      assertTrue(fragmentCount > 0);
      assertTrue(Arrays.stream(planning.getPhysicalRowCounts()).allMatch(rows -> rows > 0));
      assertArrayEquals(new boolean[fragmentCount], planning.getRowSplitSupported());
    }
  }

  @Test
  void testWriteStreamAndOpenPath(@TempDir Path tempDir) throws IOException, URISyntaxException {
    String datasetPath = tempDir.resolve("write_stream").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      TestUtils.RandomAccessDataset testDataset =
          new TestUtils.RandomAccessDataset(allocator, datasetPath);
      testDataset.createDatasetAndValidate();
      testDataset.openDatasetAndValidate();
    }
  }

  @Test
  void testCreateEmptyDataset(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("new_empty_dataset").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
    }
  }

  @Test
  void testWriteRejectsNegativeDataCacheBytes(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("negative_data_cache_bytes").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      WriteParams params =
          new WriteParams.Builder()
              .withFileWriteOptions(FileWriteOptions.builder().dataCacheBytes(-1).build())
              .build();

      assertThrows(
          IllegalArgumentException.class, () -> testDataset.createDatasetWithWriteParams(params));
    }
  }

  @Test
  void testWriteDatasetBuilderRejectsNullFileWriteOptions() {
    NullPointerException error =
        assertThrows(
            NullPointerException.class, () -> new WriteDatasetBuilder().fileWriteOptions(null));

    assertEquals("fileWriteOptions must not be null", error.getMessage());
  }

  @Test
  void testGetLanceFileFormatVersion(@TempDir Path tempDir) {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      // Test default version (V2_2)
      String defaultPath = tempDir.resolve("default_version").toString();
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, defaultPath);
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        assertEquals(LanceConstants.FILE_FORMAT_VERSION_2_2, dataset.getLanceFileFormatVersion());
        WriterVersion writerVersion = dataset.getWriterVersion().orElseThrow(AssertionError::new);
        assertEquals("lance", writerVersion.getLibrary());
        assertFalse(writerVersion.getVersion().isEmpty());
      }

      // Test LEGACY version
      String legacyPath = tempDir.resolve("legacy_version").toString();
      try (Dataset legacyDataset =
          Dataset.write()
              .allocator(allocator)
              .uri(legacyPath)
              .schema(testDataset.getSchema())
              .mode(WriteParams.WriteMode.CREATE)
              .dataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_LEGACY)
              .execute()) {
        assertEquals(
            LanceConstants.FILE_FORMAT_VERSION_0_1, legacyDataset.getLanceFileFormatVersion());
      }

      // This dataset was written before writer_version was added to the manifest.
      String historicalPath =
          Path.of("..", "test_data", "v0.7.5", "with_deletions")
              .toAbsolutePath()
              .normalize()
              .toString();
      try (Dataset historicalDataset = Dataset.open(historicalPath, allocator)) {
        assertTrue(historicalDataset.getWriterVersion().isEmpty());
      }

      // This fixture was written by lance 2.0.0-beta.1. Reading it through Dataset verifies
      // that the manifest's prerelease qualifier survives the Rust-to-Java JNI mapping.
      String prereleasePath =
          Path.of("..", "test_data", "pre_file_sizes", "index_without_file_sizes")
              .toAbsolutePath()
              .normalize()
              .toString();
      try (Dataset prereleaseDataset = Dataset.open(prereleasePath, allocator)) {
        WriterVersion writerVersion =
            prereleaseDataset.getWriterVersion().orElseThrow(AssertionError::new);
        assertEquals("lance", writerVersion.getLibrary());
        assertEquals("2.0.0", writerVersion.getVersion());
        assertEquals("beta.1", writerVersion.getPrerelease().orElseThrow(AssertionError::new));
        assertTrue(writerVersion.getBuildMetadata().isEmpty());
      }
    }
  }

  @Test
  void testWriterVersionPreservesOpaqueAndOptionalFields() {
    WriterVersion writerVersion =
        new WriterVersion("custom-writer", "release-2026", "preview.1", "build.42");

    assertEquals("custom-writer", writerVersion.getLibrary());
    assertEquals("release-2026", writerVersion.getVersion());
    assertEquals("preview.1", writerVersion.getPrerelease().orElseThrow(AssertionError::new));
    assertEquals("build.42", writerVersion.getBuildMetadata().orElseThrow(AssertionError::new));
  }

  @Test
  void testListManifestLocations(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("manifest_locations").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      testDataset.write(1, 1).close();

      List<ManifestLocation> manifests = Dataset.listManifestLocations(datasetPath);
      assertEquals(2, manifests.size());
      assertEquals(
          Set.of(1L, 2L),
          manifests.stream().map(ManifestLocation::getVersion).collect(Collectors.toSet()));
      for (ManifestLocation manifest : manifests) {
        assertTrue(manifest.getPath().contains("manifest_locations/_versions/"));
        assertFalse(manifest.getPath().startsWith("_versions/"));
        assertTrue(manifest.getPath().endsWith(".manifest"));
        assertTrue(manifest.getSizeBytes() > 0);
        assertNotNull(manifest.getNamingScheme());
      }
    }
  }

  @Test
  void testCreateDirNotExist(@TempDir Path tempDir) throws IOException, URISyntaxException {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
    }
  }

  @Test
  void testOpenInvalidPath(@TempDir Path tempDir) {
    String validPath = tempDir.resolve("Invalid_dataset").toString();
    assertThrows(
        RuntimeException.class,
        () -> {
          dataset = Dataset.open(validPath, new RootAllocator(Long.MAX_VALUE));
        });
  }

  @Test
  void testOpenMissingDatasetThrowsDatasetNotFound(@TempDir Path tempDir) {
    String missingPath = tempDir.resolve("missing_dataset").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      DatasetNotFoundException error =
          assertThrows(DatasetNotFoundException.class, () -> Dataset.open(missingPath, allocator));
      assertTrue(error.getMessage().contains("missing_dataset"), error.getMessage());
      // Handlers written for the IllegalArgumentException thrown before still catch it.
      assertInstanceOf(IllegalArgumentException.class, error);
    }
  }

  @Test
  void testCreateExistingDatasetThrowsDatasetAlreadyExists(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("existing_dataset").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      DatasetAlreadyExistsException error =
          assertThrows(DatasetAlreadyExistsException.class, testDataset::createEmptyDataset);
      assertTrue(error.getMessage().contains("existing_dataset"), error.getMessage());
      assertInstanceOf(IllegalArgumentException.class, error);
    }
  }

  @Test
  void testOpenUnknownSchemeIsNotDatasetNotFound() {
    // Invalid input is still reported as a plain IllegalArgumentException, so callers can tell it
    // apart from a missing dataset.
    try (BufferAllocator allocator = new RootAllocator()) {
      IllegalArgumentException error =
          assertThrows(
              IllegalArgumentException.class,
              () -> Dataset.open("nosuchscheme://bucket/table.lance", allocator));
      assertEquals(IllegalArgumentException.class, error.getClass(), error.getMessage());
      assertTrue(error.getMessage().contains("nosuchscheme"), error.getMessage());
    }
  }

  @Test
  void testDatasetVersion(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("dataset_version").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      ZonedDateTime before = ZonedDateTime.now();
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        ZonedDateTime time1 = dataset.getVersion().getDataTime();
        assertEquals(1, dataset.version());
        assertEquals(dataset.getVersion().getId(), dataset.version());
        assertTrue(time1.isEqual(before) || time1.isAfter(before));
        assertTrue(time1.isEqual(ZonedDateTime.now()) || time1.isBefore(ZonedDateTime.now()));
        assertEquals(time1.getZone(), Clock.systemUTC().getZone());
        assertEquals(1, dataset.latestVersion());

        // Write first batch of data
        try (Dataset dataset2 = testDataset.write(1, 5)) {
          ZonedDateTime time2 = dataset2.getVersion().getDataTime();
          assertEquals(1, dataset.version());
          assertEquals(dataset.getVersion().getId(), dataset.version());
          assertEquals(2, dataset.latestVersion());
          assertEquals(2, dataset2.version());
          assertEquals(dataset2.getVersion().getId(), dataset2.version());
          assertEquals(2, dataset2.latestVersion());
          assertTrue(time2.isEqual(before) || time2.isAfter(before));
          assertTrue(time2.isEqual(time1) || time2.isAfter(time1));
          assertTrue(time1.isEqual(dataset.getVersion().getDataTime()));

          // Open dataset with version 1
          ReadOptions options1 = new ReadOptions.Builder().setVersion(1).build();
          try (Dataset datasetV1 = Dataset.open(allocator, datasetPath, options1)) {
            assertEquals(1, datasetV1.version());
            assertEquals(datasetV1.getVersion().getId(), datasetV1.version());
            assertTrue(time1.isEqual(dataset.getVersion().getDataTime()));
            assertEquals(2, datasetV1.latestVersion());
          }

          // Write second batch of data
          try (Dataset dataset3 = testDataset.write(2, 3)) {
            ZonedDateTime time3 = dataset3.getVersion().getDataTime();
            assertEquals(1, dataset.version());
            assertEquals(dataset.getVersion().getId(), dataset.version());
            assertTrue(time1.isEqual(dataset.getVersion().getDataTime()));
            assertEquals(3, dataset.latestVersion());
            assertEquals(2, dataset2.version());
            assertEquals(dataset2.getVersion().getId(), dataset2.version());
            assertTrue(time2.isEqual(dataset2.getVersion().getDataTime()));
            assertEquals(3, dataset2.latestVersion());
            assertTrue(time3.isEqual(before) || time3.isAfter(before));
            assertEquals(3, dataset3.version());
            assertEquals(dataset3.getVersion().getId(), dataset3.version());
            assertEquals(3, dataset3.latestVersion());

            // Open dataset with version 2
            ReadOptions options2 = new ReadOptions.Builder().setVersion(2).build();
            try (Dataset datasetV2 = Dataset.open(allocator, datasetPath, options2)) {
              assertEquals(2, datasetV2.version());
              assertEquals(datasetV2.getVersion().getId(), datasetV2.version());
              assertTrue(time2.isEqual(datasetV2.getVersion().getDataTime()));
              assertEquals(3, datasetV2.latestVersion());
            }

            // Open dataset with latest version (3)
            try (Dataset datasetLatest = Dataset.open(datasetPath, allocator)) {
              assertEquals(3, datasetLatest.version());
              assertEquals(datasetLatest.getVersion().getId(), datasetLatest.version());
              assertTrue(time3.isEqual(datasetLatest.getVersion().getDataTime()));
              assertEquals(3, datasetLatest.latestVersion());
            }

            List<Version> versions = dataset.listVersions();
            assertEquals(3, versions.size());
            assertEquals(3, dataset.getVersionCount());
            assertEquals(3, dataset2.getVersionCount());
            assertEquals(3, dataset3.getVersionCount());
            assertEquals(1, versions.get(0).getId());
            assertEquals(2, versions.get(1).getId());
            assertEquals(3, versions.get(2).getId());
            assertTrue(time1.isEqual(versions.get(0).getDataTime()));
            assertTrue(time2.isEqual(versions.get(1).getDataTime()));
            assertTrue(time3.isEqual(versions.get(2).getDataTime()));
            assertArrayEquals(versions.toArray(), dataset2.listVersions().toArray());
            assertArrayEquals(versions.toArray(), dataset3.listVersions().toArray());
            dataset.checkoutLatest();
            assertEquals(3, dataset.version());
            assertEquals(dataset.getVersion().getId(), dataset.version());
            assertTrue(time3.isEqual(dataset.getVersion().getDataTime()));
            assertEquals(3, dataset.latestVersion());

            List<ManifestSummary> summaries =
                versions.stream().map(Version::getManifestSummary).collect(Collectors.toList());
            assertEquals(0, summaries.get(0).getTotalFragments());
            assertEquals(0, summaries.get(0).getTotalDataFiles());
            assertEquals(0, summaries.get(0).getTotalDataFileRows());
            assertEquals(0, summaries.get(0).getTotalRows());
            assertEquals(1, summaries.get(1).getTotalFragments());
            assertEquals(1, summaries.get(1).getTotalDataFiles());
            assertEquals(5, summaries.get(1).getTotalDataFileRows());
            assertEquals(5, summaries.get(1).getTotalRows());
            assertEquals(2, summaries.get(2).getTotalFragments());
            assertEquals(2, summaries.get(2).getTotalDataFiles());
            assertEquals(8, summaries.get(2).getTotalDataFileRows());
            assertEquals(8, summaries.get(2).getTotalRows());
          }
        }
      }
    }
  }

  @Test
  void testListVersionsWithOptions(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("list_versions_with_options").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      testDataset.write(1, 5).close();
      testDataset.write(2, 5).close();
      testDataset.write(3, 5).close();
      try (Dataset dataset = testDataset.write(4, 5)) {
        List<Version> all = dataset.listVersions();
        assertEquals(5, all.size());
        assertEquals(5, dataset.getVersionCount());

        List<Version> newest = dataset.listVersions(0, Optional.of(2L), true);
        assertEquals(Arrays.asList(all.get(4), all.get(3)), newest);

        List<Version> secondPage = dataset.listVersions(2, Optional.of(2L), true);
        assertEquals(Arrays.asList(all.get(2), all.get(1)), secondPage);

        List<Version> ascending = dataset.listVersions(3, Optional.empty(), false);
        assertEquals(Arrays.asList(all.get(3), all.get(4)), ascending);

        assertEquals(all, dataset.listVersions(0, Optional.empty(), false));
        assertTrue(dataset.listVersions(5, Optional.of(2L), false).isEmpty());
        assertTrue(dataset.listVersions(0, Optional.of(0L), false).isEmpty());
        assertThrows(
            IllegalArgumentException.class,
            () -> dataset.listVersions(-1, Optional.empty(), false));
        assertThrows(
            IllegalArgumentException.class, () -> dataset.listVersions(0, Optional.of(-1L), false));

        testDataset.write(5, 5).close();
        assertEquals(
            Arrays.asList(all.get(3), all.get(2)), dataset.listVersions(2, Optional.of(2L), true));
        assertEquals(secondPage, dataset.listVersionsBefore(4, Optional.of(2L)));
        assertEquals(
            Collections.singletonList(all.get(0)), dataset.listVersionsBefore(2, Optional.empty()));
        assertTrue(dataset.listVersionsBefore(4, Optional.of(0L)).isEmpty());
        assertThrows(
            IllegalArgumentException.class, () -> dataset.listVersionsBefore(-1, Optional.empty()));
        assertThrows(
            IllegalArgumentException.class, () -> dataset.listVersionsBefore(4, Optional.of(-1L)));
      }
    }
  }

  @Test
  void testTransactionHistory(@TempDir Path tempDir) {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset data =
          new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("history").toString());
      data.createEmptyDataset().close();
      data.write(1, 2).close();
      try (Dataset dataset = data.write(2, 2)) {
        dataset.cleanupWithPolicy(CleanupPolicy.builder().withVersions(List.of(2L)).build());
        TransactionHistoryPage page =
            dataset.transactionHistory(1, Optional.empty(), List.of("job"));
        assertTrue(page.getGaps().isEmpty());
        assertEquals(1, page.getEntries().size());
        TransactionHistoryPage.Entry entry = page.getEntries().get(0);
        assertEquals(3L, entry.getVersion());
        assertEquals(dataset.getVersion().getDataTime().toInstant(), entry.getTimestamp());
        assertEquals(Optional.of("Append"), entry.getOperation());
        assertTrue(entry.getTransactionProperties().isEmpty());
        TransactionHistoryPage rest =
            dataset.transactionHistory(2, Optional.of(entry.getVersion()), List.of());
        assertEquals(1L, rest.getEntries().get(0).getVersion());
        assertEquals(1, rest.getGaps().size());
        assertEquals(2L, rest.getGaps().get(0).getStart());
        assertEquals(2L, rest.getGaps().get(0).getEnd());
        assertThrows(
            IllegalArgumentException.class,
            () -> dataset.transactionHistory(-1, Optional.empty(), List.of()));
      }
    }
  }

  @Test
  void testDatasetCheckoutVersion(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("dataset_checkout_version").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      // version 1, empty dataset
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        assertEquals(1, dataset.version());
        assertEquals(1, dataset.latestVersion());
        assertEquals(0, dataset.countRows());
      }

      // write first batch of data, version 2
      try (Dataset dataset2 = testDataset.write(1, 5)) {
        assertEquals(2, dataset2.version());
        assertEquals(2, dataset2.latestVersion());
        assertEquals(5, dataset2.countRows());

        // checkout the dataset at version 1
        try (Dataset checkoutV1 = dataset2.checkoutVersion(1)) {
          assertNotNull(checkoutV1.getSchema());
          assertEquals(1, checkoutV1.version());
          assertEquals(2, checkoutV1.latestVersion());
          assertEquals(0, checkoutV1.countRows());
        }
      }
    }
  }

  @Test
  void testObservedTagPromotion() {
    String uri = "shared-memory://promotion-" + UUID.randomUUID() + "/table";
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset data = new TestUtils.SimpleTestDataset(allocator, uri);
      try (Dataset dataset = data.createEmptyDataset()) {
        dataset.tags().create("release", 1);
        try (TagSnapshot first = dataset.tags().observe("release");
            TagSnapshot peer = dataset.tags().observe("release")) {
          assertEquals(dataset.tags().list().get(0), first.getContents());
          peer.update(Ref.ofMain(1));
          RuntimeException stale =
              assertThrows(RuntimeException.class, () -> first.update(Ref.ofMain(1)));
          assertTrue(stale.getMessage().contains("release changed"));
          assertThrows(IllegalStateException.class, () -> peer.update(Ref.ofMain(1)));
        }
        assertEquals(1, dataset.tags().getVersion("release"));
        try (TagSnapshot release = dataset.tags().observe("release");
            TagSnapshot stale = dataset.tags().observe("release");
            Dataset target = data.write(1, 5)) {
          release.publish(target, Map.of("qa", "passed"));
          assertThrows(IllegalStateException.class, () -> release.publish(dataset, Map.of()));
          assertThrows(RuntimeException.class, () -> stale.publish(dataset, Map.of()));
          Tag published = dataset.tags().list().get(0);
          assertEquals(2, published.getVersion());
          assertEquals(Map.of("qa", "passed"), published.getMetadata());
        }
        try (TagSnapshot release = dataset.tags().observe("release")) {
          assertThrows(UnsupportedOperationException.class, release::delete);
          assertThrows(IllegalStateException.class, release::delete);
          assertEquals(2, dataset.tags().getVersion("release"));
        }
      }
    }
  }

  @Test
  void testObservedTagDeletion(@TempDir Path tempDir) {
    String uri = tempDir.resolve("retirement").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset = new TestUtils.SimpleTestDataset(allocator, uri).createEmptyDataset()) {
      dataset.tags().create("release", 1);
      TagSnapshot old;
      try {
        old = dataset.tags().observe("release");
      } catch (UnsupportedOperationException unsupportedMount) {
        assertEquals(1, dataset.tags().getVersion("release"));
        return;
      }
      try (old) {
        dataset.tags().replaceMetadata("release", Map.of("owner", "qa"));
        RuntimeException error = assertThrows(RuntimeException.class, old::delete);
        assertTrue(error.getMessage().contains("release changed"));
        assertThrows(IllegalStateException.class, old::delete);
      }
      try (TagSnapshot current = dataset.tags().observe("release")) {
        assertEquals(Map.of("owner", "qa"), current.getContents().getMetadata());
        current.delete();
        assertThrows(IllegalStateException.class, () -> current.update(Ref.ofMain(1)));
      }
      assertTrue(dataset.tags().list().isEmpty());
    }
  }

  @Test
  void testTags(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("dataset_tags").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      // version 1, empty dataset
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        assertEquals(1, dataset.version());
        dataset.tags().create("tag1", Ref.ofMain());
        dataset.tags().replaceMetadata("tag1", Map.of("description", "primary tag"));
        List<Tag> tags = dataset.tags().list();
        Tag tag1 = tags.get(0);
        assertEquals(1, tags.size());
        assertEquals(1, tag1.getVersion());
        assertEquals(Map.of("description", "primary tag"), tag1.getMetadata());
        assertTrue(tag1.getCreatedAt().isPresent());
        assertTrue(tag1.getUpdatedAt().isPresent());
        assertEquals(tag1.getCreatedAt(), tag1.getUpdatedAt());
        assertEquals(1, dataset.tags().getVersion("tag1"));
      }

      // write first batch of data, version 2
      try (Dataset dataset2 = testDataset.write(1, 5)) {
        assertEquals(2, dataset2.version());
        assertEquals(1, dataset2.tags().list().size());
        assertEquals(1, dataset2.tags().list().get(0).getVersion());
        assertEquals(1, dataset2.tags().getVersion("tag1"));
        dataset2.tags().create("tag2", Ref.ofMain(2));
        assertEquals(2, dataset2.tags().list().size());
        assertEquals(1, dataset2.tags().getVersion("tag1"));
        assertEquals(2, dataset2.tags().getVersion("tag2"));
        dataset2.tags().replaceMetadata("tag2", Map.of("description", "rollback tag"));
        Instant tag2CreatedAt =
            dataset2.tags().list().stream()
                .filter(tag -> tag.getName().equals("tag2"))
                .findFirst()
                .orElseThrow()
                .getCreatedAt()
                .orElseThrow();
        Instant tag2UpdatedAt =
            dataset2.tags().list().stream()
                .filter(tag -> tag.getName().equals("tag2"))
                .findFirst()
                .orElseThrow()
                .getUpdatedAt()
                .orElseThrow();
        assertEquals(tag2CreatedAt, tag2UpdatedAt);
        assertEquals(2, dataset2.tags().list().size());
        assertEquals(1, dataset2.tags().list().get(0).getVersion());
        assertEquals(2, dataset2.tags().list().get(1).getVersion());
        assertEquals(1, dataset2.tags().getVersion("tag1"));
        assertEquals(2, dataset2.tags().getVersion("tag2"));
        assertEquals(
            Map.of("description", "rollback tag"),
            dataset2.tags().list().stream()
                .filter(tag -> tag.getName().equals("tag2"))
                .findFirst()
                .orElseThrow()
                .getMetadata());
        dataset2.tags().update("tag2", Ref.ofMain(1));
        Instant updatedTag2CreatedAt =
            dataset2.tags().list().stream()
                .filter(tag -> tag.getName().equals("tag2"))
                .findFirst()
                .orElseThrow()
                .getCreatedAt()
                .orElseThrow();
        Instant updatedTag2UpdatedAt =
            dataset2.tags().list().stream()
                .filter(tag -> tag.getName().equals("tag2"))
                .findFirst()
                .orElseThrow()
                .getUpdatedAt()
                .orElseThrow();
        assertEquals(1, dataset2.tags().getVersion("tag2"));
        assertEquals(updatedTag2CreatedAt, tag2CreatedAt);
        assertFalse(updatedTag2UpdatedAt.isBefore(tag2UpdatedAt));
        assertEquals(
            Map.of("description", "rollback tag"),
            dataset2.tags().list().stream()
                .filter(tag -> tag.getName().equals("tag2"))
                .findFirst()
                .orElseThrow()
                .getMetadata());
        dataset2.tags().replaceMetadata("tag2", Collections.emptyMap());
        assertEquals(
            Collections.emptyMap(),
            dataset2.tags().list().stream()
                .filter(tag -> tag.getName().equals("tag2"))
                .findFirst()
                .orElseThrow()
                .getMetadata());
        dataset2.tags().delete("tag2");
        assertEquals(1, dataset2.tags().list().size());
        assertEquals(1, dataset2.tags().list().get(0).getVersion());
        assertEquals(1, dataset2.tags().getVersion("tag1"));
        assertThrows(RuntimeException.class, () -> dataset2.tags().getVersion("tag2"));

        // checkout the dataset at version 1
        try (Dataset checkoutV1 = dataset2.checkoutTag("tag1")) {
          assertNotNull(checkoutV1.getSchema());
          assertEquals(1, checkoutV1.version());
          assertEquals(2, checkoutV1.latestVersion());
          assertEquals(0, checkoutV1.countRows());
          assertEquals(1, checkoutV1.tags().list().size());
          assertEquals(1, checkoutV1.tags().list().get(0).getVersion());
          assertEquals(1, checkoutV1.tags().getVersion("tag1"));
        }

        try (Dataset branch = dataset2.createBranch("branch", Ref.ofMain(2))) {
          branch.tags().create("tag_on_branch", Ref.ofBranch("branch"));
          branch.tags().replaceMetadata("tag_on_branch", Map.of("description", "branch tag"));
          assertEquals(2, dataset2.tags().getVersion("tag_on_branch"));
          List<Tag> tags = dataset2.tags().list();
          Optional<Tag> tagOptional =
              dataset2.tags().list().stream()
                  .filter(t -> t.getName().equals("tag_on_branch"))
                  .findFirst();
          assertEquals(2, tags.size());
          assertTrue(tagOptional.isPresent());
          assertEquals(2, tagOptional.get().getVersion());
          assertEquals(Optional.of("branch"), tagOptional.get().getBranch());
          assertEquals(Map.of("description", "branch tag"), tagOptional.get().getMetadata());

          dataset2.tags().update("tag1", Ref.ofBranch("branch"));
          tags = dataset2.tags().list();
          tagOptional =
              dataset2.tags().list().stream()
                  .filter(t -> t.getName().equals("tag_on_branch"))
                  .findFirst();
          assertEquals(2, tags.size());
          assertTrue(tagOptional.isPresent());
          assertEquals(2, tagOptional.get().getVersion());
          assertEquals(Optional.of("branch"), tagOptional.get().getBranch());
        }

        assertEquals(2, dataset2.tags().list().size());
        dataset2.tags().delete("tag_on_branch");
        assertEquals(1, dataset2.tags().list().size());

        dataset2.tags().update("tag1", 2);
        assertEquals(2, dataset2.tags().getVersion("tag1"));
        Dataset.Tags tags = dataset2.tags();
        dataset2.close();
        IllegalArgumentException closed =
            assertThrows(IllegalArgumentException.class, () -> tags.update("tag1", 1));
        assertTrue(closed.getMessage().contains("Dataset is closed"));
      }
    }
  }

  @Test
  void testDatasetRestore(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("dataset_restore").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      // version 1, empty dataset
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        assertEquals(1, dataset.version());
        assertEquals(1, dataset.latestVersion());
        assertEquals(0, dataset.countRows());
      }
      // write first batch of data, version 2
      try (Dataset dataset2 = testDataset.write(1, 5)) {
        assertEquals(2, dataset2.version());
        assertEquals(2, dataset2.latestVersion());
        assertEquals(5, dataset2.countRows());
        dataset2.tags().create("tag1", 2);
        try (Dataset dataset3 = dataset2.checkoutVersion(1)) {
          assertEquals(1, dataset3.version());
          assertEquals(2, dataset3.latestVersion());
          assertEquals(0, dataset3.countRows());
          dataset3.restore();
          assertEquals(3, dataset3.version());
          assertEquals(3, dataset3.latestVersion());
          assertEquals(0, dataset3.countRows());

          try (Dataset dataset4 = dataset3.checkoutTag("tag1")) {
            assertEquals(2, dataset4.version());
            assertEquals(3, dataset4.latestVersion());
            assertEquals(5, dataset4.countRows());
            dataset4.restore();
            assertEquals(4, dataset4.version());
            assertEquals(4, dataset4.latestVersion());
            assertEquals(5, dataset4.countRows());
          }
        }
      }
    }
  }

  @Test
  void testDatasetRestoreFrom(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("dataset_restore_from").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      try (Dataset latest = testDataset.write(1, 5);
          Dataset target = latest.checkoutVersion(1)) {
        IllegalArgumentException negative =
            assertThrows(IllegalArgumentException.class, () -> target.restoreFrom(-1));
        assertTrue(negative.getMessage().contains("non-negative"));

        // Another writer publishes after the caller observed version 2.
        testDataset.write(2, 5).close();
        RuntimeException conflict =
            assertThrows(RuntimeException.class, () -> target.restoreFrom(2));
        assertTrue(conflict.getMessage().contains("latest version advanced"));
        assertEquals(1, target.version());
        assertEquals(3, target.latestVersion());

        target.restoreFrom(3);
        assertEquals(4, target.version());
        assertEquals(0, target.countRows());
      }
    }
  }

  @Test
  void testDatasetUri(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("dataset_uri").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        assertEquals(datasetPath, dataset.uri());
      }
    }
  }

  @Test
  void testOpenNonExist(@TempDir Path tempDir) throws IOException, URISyntaxException {
    String datasetPath = tempDir.resolve("non_exist").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      assertThrows(
          IllegalArgumentException.class,
          () -> {
            Dataset.open(datasetPath, allocator);
          });
    }
  }

  @Test
  void testOpenSerializedManifest(@TempDir Path tempDir) throws IOException {
    Path datasetPath = tempDir.resolve("serialized_manifest");
    try (BufferAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath.toString());

      try (Dataset dataset1 = testDataset.createEmptyDataset()) {
        assertEquals(1, dataset1.version());
        Path manifestPath = datasetPath.resolve("_versions");
        try (Stream<Path> fileStream = Files.list(manifestPath)) {
          // Ignore the version hint and the persistent local publication lock.
          assertEquals(
              1,
              fileStream
                  .filter(p -> !p.getFileName().toString().startsWith("latest_version_hint"))
                  .filter(p -> !p.getFileName().toString().equals(".lancedb_v1.lock"))
                  .count());
          ByteBuffer manifestBuffer = readManifest(manifestPath.resolve("1.manifest"));
          try (Dataset dataset2 = testDataset.write(1, 5)) {
            assertEquals(2, dataset2.version());
            assertEquals(2, dataset2.latestVersion());
            // When reading from the serialized manifest, it shouldn't know about the second dataset
            ReadOptions readOptions =
                new ReadOptions.Builder().setSerializedManifest(manifestBuffer).build();
            Dataset dataset1Manifest = Dataset.open(allocator, datasetPath.toString(), readOptions);
            assertEquals(1, dataset1Manifest.version());
          }
        }
      }
    }
  }

  @Test
  void testCreateExist(@TempDir Path tempDir) throws IOException, URISyntaxException {
    String datasetPath = tempDir.resolve("create_exist").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      assertThrows(
          IllegalArgumentException.class,
          () -> {
            testDataset.createEmptyDataset().close();
          });
    }
  }

  @Test
  void testGetSchemaWithClosedDataset(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      Dataset dataset = testDataset.createEmptyDataset();
      dataset.close();
      assertThrows(RuntimeException.class, dataset::getSchema);
    }
  }

  @Test
  void testDropColumns(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();
      assertEquals(testDataset.getSchema(), dataset.getSchema());
      dataset.dropColumns(Collections.singletonList("name"));

      Schema changedSchema =
          new Schema(
              Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))), null);

      assertEquals(changedSchema.getFields().size(), dataset.getSchema().getFields().size());
      assertEquals(
          changedSchema.getFields().stream().map(Field::getName).collect(Collectors.toList()),
          dataset.getSchema().getFields().stream()
              .map(Field::getName)
              .collect(Collectors.toList()));
    }
  }

  @Test
  void testAlterColumns(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();
      assertEquals(testDataset.getSchema(), dataset.getSchema());

      ColumnAlteration nameColumnAlteration =
          new ColumnAlteration.Builder("name")
              .rename("new_name")
              .nullable(true)
              .castTo(new ArrowType.Utf8())
              .build();

      dataset.alterColumns(Collections.singletonList(nameColumnAlteration));

      Schema changedSchema =
          new Schema(
              Arrays.asList(
                  Field.nullable("id", new ArrowType.Int(32, true)),
                  Field.notNullable("new_name", new ArrowType.Utf8())),
              null);

      assertEquals(changedSchema.getFields().size(), dataset.getSchema().getFields().size());
      assertEquals(
          changedSchema.getFields().stream().map(Field::getName).collect(Collectors.toList()),
          dataset.getSchema().getFields().stream()
              .map(Field::getName)
              .collect(Collectors.toList()));

      nameColumnAlteration =
          new ColumnAlteration.Builder("new_name")
              .rename("new_name_2")
              .castTo(new ArrowType.LargeUtf8())
              .build();

      dataset.alterColumns(Collections.singletonList(nameColumnAlteration));
      changedSchema =
          new Schema(
              Arrays.asList(
                  Field.nullable("id", new ArrowType.Int(32, true)),
                  Field.notNullable("new_name_2", new ArrowType.LargeUtf8())),
              null);

      assertEquals(changedSchema.getFields().size(), dataset.getSchema().getFields().size());
      assertEquals(
          changedSchema.getFields().stream().map(Field::getName).collect(Collectors.toList()),
          dataset.getSchema().getFields().stream()
              .map(Field::getName)
              .collect(Collectors.toList()));

      nameColumnAlteration = new ColumnAlteration.Builder("new_name_2").build();
      dataset.alterColumns(Collections.singletonList(nameColumnAlteration));
      assertNotNull(dataset.getSchema().findField("new_name_2"));
    }
  }

  @Test
  void testAlterColumnsCastType(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      // Widen "id" from Int32 to Int64. The cast target type is a parameterized ArrowType, which
      // must survive the trip to the native side; regression test for a dropped cast that left the
      // stored type unchanged.
      ColumnAlteration widenId =
          new ColumnAlteration.Builder("id").castTo(new ArrowType.Int(64, true)).build();
      dataset.alterColumns(Collections.singletonList(widenId));

      assertEquals(new ArrowType.Int(64, true), dataset.getSchema().findField("id").getType());

      // A cast combined with rename must apply both.
      ColumnAlteration renameAndWiden =
          new ColumnAlteration.Builder("id")
              .rename("id_long")
              .castTo(new ArrowType.Int(64, true))
              .build();
      dataset.alterColumns(Collections.singletonList(renameAndWiden));

      List<String> fieldNames =
          dataset.getSchema().getFields().stream().map(Field::getName).collect(Collectors.toList());
      assertFalse(fieldNames.contains("id"));
      assertTrue(fieldNames.contains("id_long"));
      assertEquals(new ArrowType.Int(64, true), dataset.getSchema().findField("id_long").getType());

      ArrowType i64 = new ArrowType.Int(64, true);
      for (List<ColumnAlteration> alts :
          List.of(
              List.of(
                  new ColumnAlteration.Builder("id_long").castTo(i64).build(),
                  new ColumnAlteration.Builder(null).rename("x").build()),
              List.of(new ColumnAlteration.Builder("missing").castTo(i64).build()))) {
        assertThrows(RuntimeException.class, () -> dataset.alterColumns(alts));
        assertEquals(0, allocator.getAllocatedMemory());
      }
    }
  }

  @Test
  void testAddColumnsByBatchUdf(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("testAddColumnsByBatchUdf").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      try (Dataset dataset = testDataset.write(1, 5)) {
        Schema outputSchema =
            new Schema(
                Collections.singletonList(
                    Field.nullable("double_id", new ArrowType.Int(32, true))));
        BatchUdf udf =
            input -> {
              IntVector id = (IntVector) input.getVector("id");
              VectorSchemaRoot output = VectorSchemaRoot.create(outputSchema, allocator);
              IntVector doubled = (IntVector) output.getVector("double_id");
              doubled.allocateNew(input.getRowCount());
              for (int i = 0; i < input.getRowCount(); i++) {
                doubled.set(i, id.get(i) * 2);
              }
              output.setRowCount(input.getRowCount());
              return output;
            };
        dataset.addColumns(
            udf, outputSchema, Optional.of(Collections.singletonList("id")), Optional.empty());

        try (LanceScanner scanner = dataset.newScan();
            ArrowReader reader = scanner.scanBatches()) {
          int rows = 0;
          while (reader.loadNextBatch()) {
            VectorSchemaRoot root = reader.getVectorSchemaRoot();
            IntVector id = (IntVector) root.getVector("id");
            IntVector doubled = (IntVector) root.getVector("double_id");
            for (int i = 0; i < root.getRowCount(); i++) {
              assertEquals(id.get(i) * 2, doubled.get(i));
            }
            rows += root.getRowCount();
          }
          assertEquals(5, rows);
        }

        DictionaryEncoding enc = new DictionaryEncoding(1L, false, new ArrowType.Int(16, true));
        Field cat = new Field("cat", new FieldType(true, ArrowType.Utf8.INSTANCE, enc), null);
        Schema dictOut =
            new Schema(List.of(Field.nullable("plain", new ArrowType.Int(32, true)), cat));
        IllegalArgumentException err =
            assertThrows(
                IllegalArgumentException.class,
                () -> dataset.addColumns(in -> null, dictOut, Optional.empty(), Optional.of(-1L)));
        assertTrue(err.getMessage().contains("Batch size"), err.getMessage());
        assertEquals(0, allocator.getAllocatedMemory());
      }
    }
  }

  @Test
  void testMigrateToNonReusableFieldIds(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("testMigrateToNonReusableFieldIds").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();
      dataset.addColumns(
          new SqlExpressions.Builder().withExpression("double_id", "id * 2").build(),
          Optional.empty());

      long versionBeforeMigration = dataset.version();
      dataset.migrateToNonReusableFieldIds();
      assertEquals(versionBeforeMigration + 1, dataset.version());
      dataset.migrateToNonReusableFieldIds();
      assertEquals(versionBeforeMigration + 1, dataset.version());

      dataset.dropColumns(Collections.singletonList("double_id"));
      dataset.addColumns(
          new SqlExpressions.Builder().withExpression("triple_id", "id * 3").build(),
          Optional.empty());
      // Without the migration, triple_id would take double_id's dropped ID (2).
      LanceField tripleId =
          dataset.getLanceSchema().fields().stream()
              .filter(f -> f.getName().equals("triple_id"))
              .findFirst()
              .orElseThrow(AssertionError::new);
      assertEquals(3, tripleId.getId());
    }
  }

  @Test
  void testAddColumnBySqlExpressions(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      SqlExpressions sqlExpressions =
          new SqlExpressions.Builder().withExpression("double_id", "id * 2").build();
      dataset.addColumns(sqlExpressions, Optional.empty());

      Schema changedSchema =
          new Schema(
              Arrays.asList(
                  Field.nullable("id", new ArrowType.Int(32, true)),
                  Field.nullable("name", new ArrowType.Utf8()),
                  Field.nullable("double_id", new ArrowType.Int(32, true))),
              null);

      assertEquals(changedSchema.getFields().size(), dataset.getSchema().getFields().size());
      assertEquals(
          changedSchema.getFields().stream().map(Field::getName).collect(Collectors.toList()),
          dataset.getSchema().getFields().stream()
              .map(Field::getName)
              .collect(Collectors.toList()));

      sqlExpressions = new SqlExpressions.Builder().withExpression("triple_id", "id * 3").build();
      dataset.addColumns(sqlExpressions, Optional.empty());
      changedSchema =
          new Schema(
              Arrays.asList(
                  Field.nullable("id", new ArrowType.Int(32, true)),
                  Field.nullable("name", new ArrowType.Utf8()),
                  Field.nullable("double_id", new ArrowType.Int(32, true)),
                  Field.nullable("triple_id", new ArrowType.Int(32, true))),
              null);
      assertEquals(changedSchema.getFields().size(), dataset.getSchema().getFields().size());
      assertEquals(
          changedSchema.getFields().stream().map(Field::getName).collect(Collectors.toList()),
          dataset.getSchema().getFields().stream()
              .map(Field::getName)
              .collect(Collectors.toList()));
    }
  }

  @Test
  void testAddColumnsByStream(@TempDir Path tempDir) throws IOException {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      try (Dataset initialDataset = testDataset.createEmptyDataset()) {
        try (Dataset datasetV1 = testDataset.write(1, 3)) {
          assertEquals(3, datasetV1.countRows());
        }
      }

      dataset = Dataset.open(datasetPath, allocator);

      Schema newColumnSchema =
          new Schema(
              Collections.singletonList(Field.nullable("age", new ArrowType.Int(32, true))), null);

      try (VectorSchemaRoot vector = VectorSchemaRoot.create(newColumnSchema, allocator);
          ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {

        IntVector ageVector = (IntVector) vector.getVector("age");
        ageVector.allocateNew(3);
        ageVector.set(0, 25);
        ageVector.set(1, 30);
        ageVector.set(2, 35);
        vector.setRowCount(3);

        class SimpleVectorReader extends ArrowReader {
          private boolean batchLoaded = false;

          protected SimpleVectorReader(BufferAllocator allocator) {
            super(allocator);
          }

          @Override
          public boolean loadNextBatch() {
            if (!batchLoaded) {
              batchLoaded = true;
              return true;
            }
            return false;
          }

          @Override
          public VectorSchemaRoot getVectorSchemaRoot() {
            return vector;
          }

          @Override
          public long bytesRead() {
            return vector.getFieldVectors().stream().mapToLong(FieldVector::getBufferSize).sum();
          }

          @Override
          protected void closeReadSource() {}

          @Override
          protected Schema readSchema() {
            return newColumnSchema;
          }
        }

        try (ArrowReader reader = new SimpleVectorReader(allocator)) {
          Data.exportArrayStream(allocator, reader, stream);

          dataset.addColumns(stream, Optional.of(3L));

          Schema expectedSchema =
              new Schema(
                  Arrays.asList(
                      Field.nullable("id", new ArrowType.Int(32, true)),
                      Field.nullable("name", new ArrowType.Utf8()),
                      Field.nullable("age", new ArrowType.Int(32, true))),
                  null);
          Schema actualSchema = dataset.getSchema();
          assertEquals(expectedSchema.getFields(), actualSchema.getFields());

          try (LanceScanner scanner = dataset.newScan()) {
            try (ArrowReader resultReader = scanner.scanBatches()) {
              assertTrue(resultReader.loadNextBatch());
              VectorSchemaRoot root = resultReader.getVectorSchemaRoot();
              assertEquals(3, root.getRowCount());

              IntVector idVector = (IntVector) root.getVector("id");
              IntVector ageVectorResult = (IntVector) root.getVector("age");
              for (int i = 0; i < 3; i++) {
                assertEquals(i, idVector.get(i));
                assertEquals(25 + i * 5, ageVectorResult.get(i));
              }
            }
          }
        }
      }
    } catch (Exception e) {
      fail("Exception occurred during test: " + e.getMessage(), e);
    }
  }

  @Test
  void testAddColumnByFieldsOrSchema(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      Field newColumnField = Field.nullable("age", new ArrowType.Int(32, true));
      dataset.addColumns(Collections.singletonList(newColumnField));
      Schema expectedSchema =
          new Schema(
              Arrays.asList(
                  Field.nullable("id", new ArrowType.Int(32, true)),
                  Field.nullable("name", new ArrowType.Utf8()),
                  Field.nullable("age", new ArrowType.Int(32, true))));
      assertEquals(expectedSchema.getFields().size(), dataset.getSchema().getFields().size());
      assertEquals(
          expectedSchema.getFields().stream().map(Field::getName).collect(Collectors.toList()),
          dataset.getSchema().getFields().stream()
              .map(Field::getName)
              .collect(Collectors.toList()));

      Field complexField =
          new Field(
              "extra",
              FieldType.nullable(new ArrowType.Struct()),
              Arrays.asList(
                  Field.nullable("tag1", new ArrowType.Int(64, true)),
                  Field.nullable("tag2", new ArrowType.Utf8())));

      Schema addedColumns =
          new Schema(
              Arrays.asList(
                  Field.nullable("height", new ArrowType.Int(64, true)),
                  Field.nullable("desc", new ArrowType.Utf8()),
                  complexField));
      dataset.addColumns(addedColumns);

      expectedSchema =
          new Schema(
              Arrays.asList(
                  Field.nullable("id", new ArrowType.Int(32, true)),
                  Field.nullable("name", new ArrowType.Utf8()),
                  Field.nullable("age", new ArrowType.Int(32, true)),
                  Field.nullable("height", new ArrowType.Int(64, true)),
                  Field.nullable("desc", new ArrowType.Utf8()),
                  complexField),
              null);

      assertEquals(expectedSchema.getFields().size(), dataset.getSchema().getFields().size());
      assertEquals(
          expectedSchema.getFields().stream().map(Field::getName).collect(Collectors.toList()),
          dataset.getSchema().getFields().stream()
              .map(Field::getName)
              .collect(Collectors.toList()));
    }
  }

  @Test
  void testDropPath(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();
      Dataset.drop(datasetPath, new HashMap<>());
    }
  }

  @Test
  void testDropRejectsNonDatasetPath(@TempDir Path tempDir) {
    Path warehouse = tempDir.resolve("warehouse");
    Path tablePath = warehouse.resolve("table.lance");
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, tablePath.toString());
      dataset = testDataset.createEmptyDataset();

      // Pointing at the parent of a dataset must not wipe out the whole warehouse.
      assertThrows(
          IllegalArgumentException.class,
          () -> Dataset.drop(warehouse.toString(), new HashMap<>()));
      assertTrue(Files.exists(tablePath));
    }
  }

  @Test
  void testTake(@TempDir Path tempDir) throws IOException, ClosedChannelException {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      try (Dataset dataset2 = testDataset.write(1, 5)) {
        List<Long> indices = Arrays.asList(1L, 4L);
        List<String> columns = Arrays.asList("id", "name");
        try (ArrowReader reader = dataset2.take(indices, columns)) {
          while (reader.loadNextBatch()) {
            VectorSchemaRoot result = reader.getVectorSchemaRoot();
            assertNotNull(result);
            assertEquals(indices.size(), result.getRowCount());

            for (int i = 0; i < indices.size(); i++) {
              assertEquals(indices.get(i).intValue(), result.getVector("id").getObject(i));
              assertNotNull(result.getVector("name").getObject(i));
            }
          }
        }
      }
    }
  }

  @Test
  void testMissingFragmentAndClosedDataset(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("missing_fragment").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        ArrowArrayStream source = ArrowArrayStream.allocateNew(allocator)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      Dataset written = testDataset.write(1, 5);
      assertEquals(0, written.getFragment(0).getId());
      for (Executable missing :
          List.<Executable>of(() -> written.getFragment(7), () -> new Fragment(written, 7))) {
        assertEquals(
            "Fragment 7 does not exist",
            assertThrows(NullPointerException.class, missing).getMessage());
      }

      written.close();
      List<String> columns = List.of("id");
      MergeInsertParams merge = new MergeInsertParams(columns);
      for (Executable call :
          List.<Executable>of(
              () -> written.getFragment(0),
              () -> written.take(List.of(0L), columns),
              () -> written.takeRows(List.of(0L), columns),
              () -> written.sample(1, columns, Optional.empty()),
              () -> written.mergeInsert(merge, source),
              () -> written.analyzeMergeInsert(merge, source))) {
        assertEquals(
            "Dataset is closed", assertThrows(IllegalArgumentException.class, call).getMessage());
      }
    }
  }

  @Test
  void testTakeRows(@TempDir Path tempDir) throws IOException, ClosedChannelException {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      try (Dataset dataset2 = testDataset.write(1, 5)) {
        // For a single-fragment dataset, physical row IDs match row offsets
        List<Long> rowIds = Arrays.asList(1L, 4L);
        List<String> columns = Arrays.asList("id", "name");
        try (ArrowReader reader = dataset2.takeRows(rowIds, columns)) {
          while (reader.loadNextBatch()) {
            VectorSchemaRoot result = reader.getVectorSchemaRoot();
            assertNotNull(result);
            assertEquals(rowIds.size(), result.getRowCount());

            for (int i = 0; i < rowIds.size(); i++) {
              assertEquals(rowIds.get(i).intValue(), result.getVector("id").getObject(i));
              assertNotNull(result.getVector("name").getObject(i));
            }
          }
        }

        // Verify input order is preserved: reversed input yields reversed output
        List<Long> reversed = Arrays.asList(4L, 1L);
        try (ArrowReader reader = dataset2.takeRows(reversed, columns)) {
          assertTrue(reader.loadNextBatch());
          VectorSchemaRoot result = reader.getVectorSchemaRoot();
          assertEquals(4, result.getVector("id").getObject(0));
          assertEquals(1, result.getVector("id").getObject(1));
        }

        // Empty row IDs should be rejected
        assertThrows(
            IllegalArgumentException.class,
            () -> {
              dataset2.takeRows(Collections.emptyList(), columns);
            });
        assertThrows(
            IllegalArgumentException.class,
            () -> {
              dataset2.takeRows(null, columns);
            });
      }
    }
  }

  @Test
  void testTakeStructProjection(@TempDir Path tempDir) throws Exception {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset = createStructTakeDataset(allocator, datasetPath)) {
      assertEquals(2, dataset.getFragments().size());
      List<Long> rowIds = listRowIds(dataset);

      try (ArrowReader reader = dataset.take(Arrays.asList(0L, 4L), Arrays.asList("id", "s.x"))) {
        assertStructTakeResult(reader, new long[] {0L, 4L}, new Integer[] {0, 40});
      }

      // The row IDs come from a scan, so the selectors are physical and cross fragments.
      try (ArrowReader reader =
          dataset.takeRows(
              Arrays.asList(rowIds.get(5), rowIds.get(0)), Arrays.asList("id", "s.x"))) {
        assertStructTakeResult(reader, new long[] {5L, 0L}, new Integer[] {50, 0});
      }
    }
  }

  @ParameterizedTest(name = "{0} rejects {1}")
  @MethodSource("missingStructProjections")
  void testTakeRejectsMissingStructProjection(String api, String missingPath, @TempDir Path tempDir)
      throws Exception {
    Path datasetPath =
        tempDir.resolve("testTakeRejectsMissingStructProjection-" + missingPath.replace('.', '-'));
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset = createStructTakeDataset(allocator, datasetPath.toString())) {
      List<Long> selectors;
      if (api.equals("take")) {
        selectors = Arrays.asList(0L, 4L);
      } else {
        List<Long> rowIds = listRowIds(dataset);
        selectors = Arrays.asList(rowIds.get(0), rowIds.get(5));
      }
      List<String> columns = Arrays.asList("id", missingPath);

      RuntimeException error =
          assertThrows(
              RuntimeException.class,
              () -> {
                try (ArrowReader reader =
                    api.equals("take")
                        ? dataset.take(selectors, columns)
                        : dataset.takeRows(selectors, columns)) {
                  fail("expected " + api + " to reject the projection path " + missingPath);
                }
              });
      // A Java precondition failure is an IllegalArgumentException, and a native call that
      // failed to throw would leave null Arrow data and surface as a NullPointerException.
      assertEquals(RuntimeException.class, error.getClass(), error.toString());
      String message = error.getMessage();
      assertNotNull(message);
      assertTrue(message.contains("Field '" + missingPath + "' not found"), message);
    }
  }

  @Test
  void testSample(@TempDir Path tempDir) throws IOException {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      try (Dataset dataset2 = testDataset.write(1, 20)) {
        // Sample without fragment filter
        List<String> columns = Arrays.asList("id", "name");
        try (ArrowReader reader = dataset2.sample(5, columns)) {
          assertTrue(reader.loadNextBatch());
          VectorSchemaRoot result = reader.getVectorSchemaRoot();
          assertNotNull(result);
          assertEquals(5, result.getRowCount());
          assertEquals(2, result.getSchema().getFields().size());
        }

        // Sample with fragment filter
        List<Fragment> fragments = dataset2.getFragments();
        assertFalse(fragments.isEmpty());
        List<Integer> fragmentIds =
            fragments.stream().map(f -> f.getId()).collect(Collectors.toList());
        try (ArrowReader reader = dataset2.sample(3, columns, Optional.of(fragmentIds))) {
          assertTrue(reader.loadNextBatch());
          VectorSchemaRoot result = reader.getVectorSchemaRoot();
          assertNotNull(result);
          assertEquals(3, result.getRowCount());
        }

        // Sample more than available rows returns all rows
        try (ArrowReader reader = dataset2.sample(100, columns)) {
          assertTrue(reader.loadNextBatch());
          VectorSchemaRoot result = reader.getVectorSchemaRoot();
          assertNotNull(result);
          assertEquals(20, result.getRowCount());
        }
      }
    }
  }

  @Test
  void testCountRows(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      try (Dataset dataset2 = testDataset.write(1, 5)) {
        assertEquals(5, dataset2.countRows());
        // get id = 3 and 4
        assertEquals(2, dataset2.countRows("id > 2"));

        assertThrows(IllegalArgumentException.class, () -> dataset2.countRows(null));
        assertThrows(IllegalArgumentException.class, () -> dataset2.countRows(""));
      }
    }
  }

  @Test
  void testCandidateFragmentIds(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("candidate_fragments").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset = new TestUtils.SimpleTestDataset(allocator, path);
      dataset = testDataset.createEmptyDataset();
      // Reserving IDs puts the second fragment at 2^31, which Java sees as a negative int.
      try (Dataset first = testDataset.write(dataset.version(), 5);
          Transaction reserve =
              new Transaction.Builder()
                  .readVersion(first.version())
                  .operation(ReserveFragments.builder().numFragments(Integer.MAX_VALUE).build())
                  .build();
          Dataset reserved = new CommitBuilder(first).execute(reserve);
          Dataset populated = testDataset.write(reserved.version(), 5)) {
        int[] ids = populated.getFragments().stream().mapToInt(Fragment::getId).toArray();
        assertArrayEquals(new int[] {0, Integer.MIN_VALUE}, ids);
        assertArrayEquals(ids, populated.candidateFragmentIds("id >= 0"));

        long secondAddress = Integer.toUnsignedLong(ids[1]) << 32;
        int[] secondOnly =
            populated.candidateFragmentIds("_rowaddr = " + Long.toUnsignedString(secondAddress));
        assertArrayEquals(new int[] {ids[1]}, secondOnly);
        try (LanceScanner scanner =
            populated.newScan(
                new ScanOptions.Builder()
                    .fragmentIds(Arrays.stream(secondOnly).boxed().collect(Collectors.toList()))
                    .filter("id >= 0")
                    .build())) {
          assertEquals(5, scanner.countRows());
        }
        assertThrows(IllegalArgumentException.class, () -> populated.candidateFragmentIds(null));
        assertThrows(IllegalArgumentException.class, () -> populated.candidateFragmentIds(""));
        assertArrayEquals(new int[0], dataset.candidateFragmentIds("id >= 0"));
      }
    }
  }

  @Test
  void testCalculateDataSize(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      try (Dataset dataset2 = testDataset.write(1, 5)) {
        assertEquals(112, dataset2.calculateDataSize());
        assertEquals(0, dataset2.getReferencedBlobObjectBytes());
      }
      String historicalPath =
          Path.of("..", "test_data", "v11.0.0", "blob_sidecars").toAbsolutePath().toString();
      try (Dataset historical = Dataset.open(historicalPath, allocator)) {
        assertEquals(48, historical.getReferencedBlobObjectBytes());
      }
    }
  }

  @Test
  void testIoStats(@TempDir Path tempDir) throws Exception {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();

      Dataset closed;
      try (Dataset dataset2 = testDataset.write(1, 5)) {
        closed = dataset2;
        dataset2.ioStatsIncremental();
        try (LanceScanner scanner = dataset2.newScan();
            ArrowReader reader = scanner.scanBatches()) {
          int rows = 0;
          while (reader.loadNextBatch()) {
            rows += reader.getVectorSchemaRoot().getRowCount();
          }
          assertEquals(5, rows);
        }

        IoStats scan = dataset2.ioStatsSnapshot();
        assertTrue(scan.getReadIops() > 0, scan.toString());
        assertTrue(scan.getReadBytes() > scan.getReadIops(), scan.toString());
        assertEquals(0, scan.getWriteIops());
        assertEquals(0, scan.getWrittenBytes());
        // A snapshot leaves the counters alone.
        assertSameIoStats(scan, dataset2.ioStatsSnapshot());
        // An incremental read returns the same counts, then clears them.
        assertSameIoStats(scan, dataset2.ioStatsIncremental());
        assertSameIoStats(new IoStats(0, 0, 0, 0), dataset2.ioStatsSnapshot());

        dataset2.delete("id = 0");
        IoStats write = dataset2.ioStatsIncremental();
        assertTrue(write.getWriteIops() > 0, write.toString());
        assertTrue(write.getWrittenBytes() > write.getWriteIops(), write.toString());
        assertSameIoStats(new IoStats(0, 0, 0, 0), dataset2.ioStatsSnapshot());
      }
      assertThrows(IllegalArgumentException.class, closed::ioStatsSnapshot);
      assertThrows(IllegalArgumentException.class, closed::ioStatsIncremental);
    }
  }

  private static void assertSameIoStats(IoStats expected, IoStats actual) {
    assertEquals(expected.getReadIops(), actual.getReadIops(), actual.toString());
    assertEquals(expected.getReadBytes(), actual.getReadBytes(), actual.toString());
    assertEquals(expected.getWriteIops(), actual.getWriteIops(), actual.toString());
    assertEquals(expected.getWrittenBytes(), actual.getWrittenBytes(), actual.toString());
  }

  @Test
  void testDeleteRows(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      try (Dataset dataset2 = testDataset.write(1, 5)) {
        // Initially there are 5 rows
        assertEquals(5, dataset2.countRows());

        // Delete rows where id > 2 (should delete id=3, id=4)
        dataset2.delete("id > 2");

        // Now verify we have 3 rows left (id=0, id=1, id=2)
        assertEquals(3, dataset2.countRows());

        // Verify the rows that remain
        assertEquals(0, dataset2.countRows("id > 2"));
        assertEquals(3, dataset2.countRows("id <= 2"));

        // Delete another row
        dataset2.delete("id = 1");

        // Now verify we have 2 rows left (id=0, id=2)
        assertEquals(2, dataset2.countRows());
        assertEquals(1, dataset2.countRows("id = 0"));
        assertEquals(1, dataset2.countRows("id = 2"));
        assertEquals(0, dataset2.countRows("id = 1"));
      }
    }
  }

  @Test
  void testUpdateConfig(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();
      assertEquals(1, dataset.version());
      Map<String, String> originalConfig = dataset.getConfig();
      Map<String, String> updateConfig = new HashMap<>();
      updateConfig.put("key1", "value1");
      updateConfig.put("key2", "value2");

      UpdateMap configUpdate = UpdateMap.builder().updates(updateConfig).replace(false).build();

      dataset =
          dataset
              .newTransactionBuilder()
              .operation(UpdateConfig.builder().configUpdates(configUpdate).build())
              .build()
              .commit();
      originalConfig.putAll(updateConfig);
      assertEquals(2, dataset.version());
      Map<String, String> currentConfig = dataset.getConfig();
      for (String configKey : currentConfig.keySet()) {
        assertEquals(currentConfig.get(configKey), originalConfig.get(configKey));
      }
      assertEquals(originalConfig.size(), currentConfig.size());

      Map<String, String> updateConfig2 = new HashMap<>();
      updateConfig2.put("key1", "value3");

      UpdateMap configUpdate2 = UpdateMap.builder().updates(updateConfig2).replace(false).build();

      dataset =
          dataset
              .newTransactionBuilder()
              .operation(UpdateConfig.builder().configUpdates(configUpdate2).build())
              .build()
              .commit();
      currentConfig = dataset.getConfig();
      originalConfig.putAll(updateConfig2);
      assertEquals(3, dataset.version());
      for (String configKey : currentConfig.keySet()) {
        assertEquals(currentConfig.get(configKey), originalConfig.get(configKey));
      }
      assertEquals(originalConfig.size(), currentConfig.size());
    }
  }

  @Test
  @SuppressWarnings("deprecation")
  void testUpdateConfigMethodKeepsOtherKeys(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("testUpdateConfigMethodKeepsOtherKeys").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset created = testDataset.createEmptyDataset()) {
        Map<String, String> expected = new HashMap<>(created.getConfig());

        created.updateConfig(Map.of("lance.auto_cleanup.interval", "20", "key1", "value1"));
        expected.put("lance.auto_cleanup.interval", "20");
        expected.put("key1", "value1");
        assertEquals(expected, created.getConfig());

        created.updateConfig(Map.of("key1", "value2", "key2", "value3"));
        expected.put("key1", "value2");
        expected.put("key2", "value3");
        assertEquals(expected, created.getConfig());
      }
      try (Dataset reopened = Dataset.open(datasetPath, allocator)) {
        assertEquals("20", reopened.getConfig().get("lance.auto_cleanup.interval"));
        assertEquals("value2", reopened.getConfig().get("key1"));
        assertEquals("value3", reopened.getConfig().get("key2"));
      }
    }
  }

  @Test
  void testDeleteConfigKeys(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();
      assertEquals(1, dataset.version());
      Map<String, String> originalConfig = dataset.getConfig();
      Map<String, String> config = new HashMap<>();
      config.put("key1", "value1");
      config.put("key2", "value2");

      UpdateMap configUpdate = UpdateMap.builder().updates(config).replace(false).build();

      dataset =
          dataset
              .newTransactionBuilder()
              .operation(UpdateConfig.builder().configUpdates(configUpdate).build())
              .build()
              .commit();
      assertEquals(2, dataset.version());
      Map<String, String> currentConfig = dataset.getConfig();
      assertTrue(currentConfig.keySet().containsAll(config.keySet()));
      assertEquals(originalConfig.size() + 2, currentConfig.size());

      Set<String> deleteKeys = new HashSet<>();
      deleteKeys.add("key1");
      dataset.deleteConfigKeys(deleteKeys);
      assertEquals(3, dataset.version());
      originalConfig = currentConfig;
      currentConfig = dataset.getConfig();
      assertEquals(originalConfig.size() - 1, currentConfig.size());
      assertTrue(currentConfig.containsKey("key2"));
      assertFalse(currentConfig.containsKey("key1"));
      deleteKeys.add("key2");
      dataset.deleteConfigKeys(deleteKeys);
      assertEquals(4, dataset.version());
      currentConfig = dataset.getConfig();
      assertEquals(originalConfig.size() - 2, currentConfig.size());
      assertFalse(currentConfig.containsKey("key2"));
      assertFalse(currentConfig.containsKey("key1"));
    }
  }

  @Test
  void testGetLanceSchema(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.ComplexTestDataset testDataset =
          new TestUtils.ComplexTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();
      // Resolve the constructors once, then reuse them from other attached threads.
      assertEquals(testDataset.getSchema(), dataset.getLanceSchema().asArrowSchema());
      IntStream.range(0, 8)
          .parallel()
          .forEach(
              ignored ->
                  assertEquals(testDataset.getSchema(), dataset.getLanceSchema().asArrowSchema()));
    }
  }

  @Test
  void testLanceSchemaWithFixedSizeListItems(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("testLanceSchemaWithFixedSizeListItems").toString();
    Schema schema =
        new Schema(
            Arrays.asList(
                fixedSizeList(
                    "structs",
                    new Field(
                        "item",
                        FieldType.nullable(ArrowType.Struct.INSTANCE),
                        Arrays.asList(
                            Field.nullable("x", new ArrowType.Int(32, true)),
                            Field.nullable("y", ArrowType.Utf8.INSTANCE)))),
                fixedSizeList(
                    "timestamps",
                    Field.nullable(
                        "item",
                        new ArrowType.Timestamp(
                            org.apache.arrow.vector.types.TimeUnit.MICROSECOND, "UTC"))),
                fixedSizeList(
                    "naive_timestamps",
                    Field.nullable(
                        "item",
                        new ArrowType.Timestamp(
                            org.apache.arrow.vector.types.TimeUnit.MICROSECOND, null))),
                fixedSizeList(
                    "binaries", Field.nullable("item", new ArrowType.FixedSizeBinary(4)))),
            null);
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset created =
            Dataset.write().allocator(allocator).uri(datasetPath).schema(schema).execute()) {
      assertEquals(schema, created.getSchema());
      assertEquals(schema, created.getLanceSchema().asArrowSchema());
      try (Transaction transaction = created.readTransaction().orElseThrow()) {
        assertEquals(schema, ((Overwrite) transaction.operation()).schema());
      }
    }
  }

  private static Field fixedSizeList(String name, Field item) {
    return new Field(
        name, FieldType.nullable(new ArrowType.FixedSizeList(2)), Collections.singletonList(item));
  }

  private static Field keyField(String name, String key, String value) {
    ArrowType int64 = new ArrowType.Int(64, true);
    Map<String, String> metadata = Map.of("lance-schema:unenforced-" + key, value);
    return new Field(name, new FieldType(false, int64, null, metadata), null);
  }

  @Test
  void testUnenforcedKeysIncludeNestedFields(@TempDir Path tempDir) {
    // Field ids follow this order: unpositioned 0, a 1, a.id 2, a.ts 3, id 4, tags 5, item 6,
    // other 7.
    Field unpositioned = keyField("unpositioned", "primary-key", "true");
    Field id = keyField("id", "primary-key:position", "1");
    Field other = keyField("other", "primary-key", "true");
    Schema schema =
        new Schema(
            List.of(
                unpositioned,
                new Field(
                    "a",
                    FieldType.notNullable(ArrowType.Struct.INSTANCE),
                    List.of(
                        keyField("id", "primary-key:position", "2"),
                        keyField("ts", "clustering-key:position", "2"))),
                id,
                new Field(
                    "tags",
                    FieldType.notNullable(ArrowType.List.INSTANCE),
                    List.of(keyField("item", "clustering-key:position", "1"))),
                other));
    String uri = tempDir.resolve("nested_keys").toString();
    try (RootAllocator allocator = new RootAllocator();
        Dataset dataset = Dataset.write().allocator(allocator).uri(uri).schema(schema).execute()) {
      LanceSchema lanceSchema = dataset.getLanceSchema();
      assertArrayEquals(
          new int[] {4, 2, 0, 7},
          lanceSchema.getUnenforcedPrimaryKey().stream().mapToInt(LanceField::getId).toArray());
      assertArrayEquals(
          new int[] {6, 3},
          lanceSchema.getUnenforcedClusteringKey().stream().mapToInt(LanceField::getId).toArray());

      Schema reordered = new Schema(List.of(other, unpositioned, id));
      try (SourcedTransaction txn =
              dataset
                  .newTransactionBuilder()
                  .operation(Project.builder().schema(reordered).build())
                  .build();
          Dataset projected = txn.commit()) {
        assertArrayEquals(
            new int[] {4, 0, 7},
            projected.getLanceSchema().getUnenforcedPrimaryKey().stream()
                .mapToInt(LanceField::getId)
                .toArray());
      }
    }
  }

  private static void writeDictionaryDataset(BufferAllocator allocator, String path)
      throws IOException {
    ArrowType.Int int16 = new ArrowType.Int(16, true);
    DictionaryEncoding encoding = new DictionaryEncoding(0, false, int16);
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    VarCharVector values = new VarCharVector("values", allocator);
    try (DictionaryProvider.MapDictionaryProvider provider =
            new DictionaryProvider.MapDictionaryProvider(new Dictionary(values, encoding));
        VectorSchemaRoot root =
            VectorSchemaRoot.of(
                new SmallIntVector("plain", allocator),
                new SmallIntVector("category", new FieldType(true, int16, encoding), allocator));
        ArrowStreamWriter writer = new ArrowStreamWriter(root, provider, out)) {
      values.setSafe(0, "red".getBytes(StandardCharsets.UTF_8));
      values.setSafe(1, "blue".getBytes(StandardCharsets.UTF_8));
      values.setValueCount(2);
      SmallIntVector plain = (SmallIntVector) root.getVector("plain");
      SmallIntVector category = (SmallIntVector) root.getVector("category");
      for (int i = 0; i < 4; i++) {
        plain.setSafe(i, i + 1);
        category.setSafe(i, i % 2);
      }
      category.setNull(3);
      root.setRowCount(4);
      writer.start();
      writer.writeBatch();
      writer.end();
    }
    try (ArrowStreamReader reader =
            new ArrowStreamReader(new ByteArrayInputStream(out.toByteArray()), allocator);
        Dataset written =
            Dataset.write()
                .allocator(allocator)
                .uri(path)
                .reader(reader)
                .dataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_2_2)
                .maxRowsPerFile(2)
                .execute()) {
      assertEquals(2, written.getFragments().size());
    }
  }

  @Test
  void testDictionarySchema(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("dictionary").toString();
    ArrowType.Int int16 = new ArrowType.Int(16, true);
    try (RootAllocator allocator = new RootAllocator()) {
      writeDictionaryDataset(allocator, path);
      try (Dataset dataset = Dataset.open(path, allocator)) {
        assertEquals(2, dataset.countRows("category = 'red'"));
        assertEquals(1, dataset.countRows("category IS NULL"));
        Schema schema = dataset.getSchema();
        assertEquals(int16, schema.findField("plain").getType());
        assertNull(schema.findField("plain").getDictionary());
        Field category = schema.findField("category");
        assertEquals(new DictionaryEncoding(0, false, int16), category.getDictionary());
        assertEquals(ArrowType.Utf8.INSTANCE, category.getType());
        LanceSchema lanceSchema = dataset.getLanceSchema();
        assertEquals(1, lanceSchema.fields().get(1).getId());
        assertEquals(schema, lanceSchema.asArrowSchema());

        DataFile file = dataset.getFragments().get(0).metadata().getFiles().get(0);
        try (LanceFileReader reader =
            LanceFileReader.open(Path.of(path, "data", file.getPath()).toString(), allocator)) {
          assertEquals(category, reader.schema().findField("category"));
        }
      }
    }
  }

  @Test
  void testAggregateSplitDictionary(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("dictionary").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      writeDictionaryDataset(allocator, path);
      try (Dataset dataset = Dataset.open(path, allocator);
          LanceScanner scanner = dataset.newScan(TestUtils.aggregateScan("keys").build());
          AggregateSplitPlan plan =
              scanner.planAggregateSplits(SplitOptions.builder().maxRows(4).build())) {
        assertEquals(1, plan.getSplits().size());
        Field key = plan.getPartialSchema().getFields().get(0);
        assertEquals(ArrowType.Utf8.INSTANCE, key.getType());
        assertEquals(new ArrowType.Int(16, true), key.getDictionary().getIndexType());
        ArrowReader input = scanner.executeAggregateSplit(plan.getSplits().get(0));
        try (ArrowReader result = plan.merge(input)) {
          VectorSchemaRoot root = result.getVectorSchemaRoot();
          Field indices = root.getSchema().getFields().get(0);
          assertEquals(key.getDictionary().getIndexType(), indices.getType());
          Map<String, Long> counts = new HashMap<>();
          while (result.loadNextBatch()) {
            Dictionary dict = result.lookup(indices.getDictionary().getId());
            for (int i = 0; i < root.getRowCount(); i++) {
              Short index = (Short) root.getVector(0).getObject(i);
              String value = index == null ? "null" : dict.getVector().getObject(index).toString();
              assertNull(counts.put(value, (Long) root.getVector(1).getObject(i)));
            }
          }
          assertEquals(Map.of("red", 2L, "blue", 1L, "null", 1L), counts);
        }
      }
    }
  }

  @Test
  void testProjectedDictionarySchema(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("projected").toString();
    ScanOptions options = new ScanOptions.Builder().columns(List.of("category")).build();
    try (RootAllocator allocator = new RootAllocator()) {
      writeDictionaryDataset(allocator, path);
      try (Dataset dataset = Dataset.open(path, allocator);
          LanceScanner scanner = dataset.newScan(options);
          AsyncScanner async = AsyncScanner.create(dataset, options, allocator);
          ArrowReader batches = scanner.scanBatches()) {
        Field category = dataset.getSchema().findField("category");
        Schema projected = new Schema(List.of(category));
        assertEquals(projected, scanner.schema());
        assertEquals(projected, async.schema());
        // Record batches keep the index vector and supply values through the reader.
        assertTrue(batches.loadNextBatch());
        Field indices = batches.getVectorSchemaRoot().getSchema().findField("category");
        assertEquals(category.getDictionary(), indices.getDictionary());
        assertEquals(category.getDictionary().getIndexType(), indices.getType());
        assertEquals(
            category.getType(), batches.lookup(indices.getDictionary().getId()).getVectorType());
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testWriteDictionaryFragments(boolean supplySchema, @TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("dictionary").toString();
    try (RootAllocator allocator = new RootAllocator()) {
      writeDictionaryDataset(allocator, path);
      try (Dataset original = Dataset.open(path, allocator)) {
        List<FragmentMetadata> fragments = new ArrayList<>();
        try (LanceScanner scanner = original.newScan();
            ArrowReader reader = scanner.scanBatches()) {
          WriteFragmentBuilder writer =
              Fragment.write()
                  .datasetUri(path)
                  .allocator(allocator)
                  .mode(WriteParams.WriteMode.APPEND);
          if (supplySchema) {
            writer.schema(original.getLanceSchema());
          }
          while (reader.loadNextBatch()) {
            fragments.addAll(writer.data(reader.getVectorSchemaRoot(), reader).execute());
          }
        }
        try (SourcedTransaction txn =
                original
                    .newTransactionBuilder()
                    .operation(Append.builder().fragments(fragments).build())
                    .build();
            Dataset appended = txn.commit()) {
          assertEquals(8, appended.countRows());
          assertEquals(4, appended.countRows("category = 'red'"));
          assertEquals(2, appended.countRows("plain = 2 AND category = 'blue'"));
          assertEquals(2, appended.countRows("plain = 4 AND category IS NULL"));
        }
      }
    }
  }

  private static Field dictionaryIndexField(String name, long id) {
    ArrowType.Int indexType = new ArrowType.Int(16, true);
    DictionaryEncoding encoding = new DictionaryEncoding(id, false, indexType);
    return new Field(name, new FieldType(true, indexType, encoding), null);
  }

  private static Dictionary stringDictionary(
      BufferAllocator allocator, Field field, String... values) {
    VarCharVector vector = new VarCharVector(field.getName(), allocator);
    for (int i = 0; i < values.length; i++) {
      vector.setSafe(i, values[i].getBytes(StandardCharsets.UTF_8));
    }
    vector.setValueCount(values.length);
    return new Dictionary(vector, field.getDictionary());
  }

  // Replay the same indices with each batch's provider, then commit all fragments together.
  private static Dataset writeDictionaryBatches(
      BufferAllocator allocator, Path dir, VectorSchemaRoot root, DictionaryProvider... providers) {
    String path = dir.resolve("dictionary").toString();
    List<Field> fields = new ArrayList<>();
    Set<Long> ids = new HashSet<>();
    for (Field field : root.getSchema().getFields()) {
      fields.add(DictionaryUtility.toMessageFormat(field, providers[0], ids));
    }
    try (Dataset empty =
        Dataset.write()
            .allocator(allocator)
            .uri(path)
            .schema(new Schema(fields))
            .dataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_2_2)
            .execute()) {
      WriteFragmentBuilder writer =
          Fragment.write()
              .allocator(allocator)
              .datasetUri(path)
              .mode(WriteParams.WriteMode.APPEND)
              .maxRowsPerFile(2);
      List<FragmentMetadata> fragments = new ArrayList<>();
      for (DictionaryProvider provider : providers) {
        fragments.addAll(writer.data(root, provider).execute());
      }
      try (SourcedTransaction txn =
          empty
              .newTransactionBuilder()
              .operation(Append.builder().fragments(fragments).build())
              .build()) {
        return txn.commit();
      }
    }
  }

  @ParameterizedTest(name = "shared dictionary = {0}")
  @ValueSource(booleans = {false, true})
  void testWriteMultipleDictionaryColumns(boolean shared, @TempDir Path dir) {
    Field departure = dictionaryIndexField("departure", 42);
    Field arrival = dictionaryIndexField("arrival", shared ? 42 : 73);
    try (RootAllocator allocator = new RootAllocator();
        DictionaryProvider.MapDictionaryProvider provider =
            new DictionaryProvider.MapDictionaryProvider(
                stringDictionary(allocator, departure, "Beijing", "Shanghai"));
        VectorSchemaRoot root =
            VectorSchemaRoot.create(new Schema(List.of(departure, arrival)), allocator)) {
      if (!shared) {
        provider.put(stringDictionary(allocator, arrival, "Paris", "London"));
      }
      SmallIntVector from = (SmallIntVector) root.getVector("departure");
      SmallIntVector to = (SmallIntVector) root.getVector("arrival");
      from.setSafe(0, 0);
      from.setSafe(1, 1);
      from.setSafe(2, 0);
      to.setSafe(0, 1);
      to.setSafe(1, 0);
      to.setNull(2);
      root.setRowCount(3);
      try (Dataset written = writeDictionaryBatches(allocator, dir, root, provider)) {
        assertEquals(2, written.getFragments().size());
        assertEquals(3, written.countRows());
        String first = shared ? "Shanghai" : "London";
        String second = shared ? "Beijing" : "Paris";
        assertEquals(1, written.countRows("departure = 'Beijing' AND arrival = '" + first + "'"));
        assertEquals(1, written.countRows("departure = 'Shanghai' AND arrival = '" + second + "'"));
        assertEquals(1, written.countRows("departure = 'Beijing' AND arrival IS NULL"));
      }
    }
  }

  @Test
  void testWriteNestedDictionaryColumn(@TempDir Path dir) {
    Field label = dictionaryIndexField("label", 17);
    Field id = Field.notNullable("id", new ArrowType.Int(32, true));
    Field info =
        new Field("info", FieldType.nullable(ArrowType.Struct.INSTANCE), List.of(id, label));
    try (RootAllocator allocator = new RootAllocator();
        DictionaryProvider.MapDictionaryProvider provider =
            new DictionaryProvider.MapDictionaryProvider(
                stringDictionary(allocator, label, "red", "blue"));
        VectorSchemaRoot root = VectorSchemaRoot.create(new Schema(List.of(info)), allocator)) {
      root.allocateNew();
      StructVector parent = (StructVector) root.getVector("info");
      IntVector ids = (IntVector) parent.getChild("id");
      SmallIntVector child = (SmallIntVector) parent.getChild("label");
      for (int i = 0; i < 3; i++) {
        parent.setIndexDefined(i);
        ids.setSafe(i, i);
      }
      child.setSafe(0, 1);
      child.setNull(1);
      child.setSafe(2, 0);
      root.setRowCount(3);
      try (Dataset written = writeDictionaryBatches(allocator, dir, root, provider)) {
        assertEquals(3, written.countRows());
        assertEquals(1, written.countRows("info.id = 0 AND info.label = 'blue'"));
        assertEquals(1, written.countRows("info.id = 1 AND info.label IS NULL"));
        assertEquals(1, written.countRows("info.id = 2 AND info.label = 'red'"));
      }
    }
  }

  @Test
  void testDictionaryValuesChangeBetweenBatches(@TempDir Path dir) throws Exception {
    Field category = dictionaryIndexField("category", 42);
    try (RootAllocator allocator = new RootAllocator();
        DictionaryProvider.MapDictionaryProvider first =
            new DictionaryProvider.MapDictionaryProvider(
                stringDictionary(allocator, category, "red", "blue"));
        DictionaryProvider.MapDictionaryProvider second =
            new DictionaryProvider.MapDictionaryProvider(
                stringDictionary(allocator, category, "green", "red"));
        VectorSchemaRoot root = VectorSchemaRoot.create(new Schema(List.of(category)), allocator)) {
      SmallIntVector indices = (SmallIntVector) root.getVector("category");
      indices.setSafe(0, 0);
      indices.setSafe(1, 1);
      root.setRowCount(2);
      try (Dataset written = writeDictionaryBatches(allocator, dir, root, first, second);
          LanceScanner scanner = written.newScan();
          ArrowReader reader = scanner.scanBatches()) {
        assertEquals(2, written.getFragments().size());
        List<String> decoded = new ArrayList<>();
        while (reader.loadNextBatch()) {
          SmallIntVector keys = (SmallIntVector) reader.getVectorSchemaRoot().getVector("category");
          Dictionary dictionary = reader.lookup(keys.getField().getDictionary().getId());
          for (int i = 0; i < keys.getValueCount(); i++) {
            decoded.add(dictionary.getVector().getObject(keys.get(i)).toString());
          }
        }
        assertEquals(List.of("red", "blue", "green", "red"), decoded);
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testFragmentRequiresDictionaryProvider(boolean supplyEmptyProvider, @TempDir Path tempDir) {
    Field plain = Field.nullable("plain", new ArrowType.Int(16, true));
    Field category = dictionaryIndexField("category", 42);
    try (RootAllocator allocator = new RootAllocator();
        DictionaryProvider.MapDictionaryProvider empty =
            new DictionaryProvider.MapDictionaryProvider();
        VectorSchemaRoot root =
            VectorSchemaRoot.create(new Schema(List.of(plain, category)), allocator)) {
      WriteFragmentBuilder writer =
          Fragment.write().datasetUri(tempDir.toString()).allocator(allocator);
      if (supplyEmptyProvider) {
        writer.data(root, empty);
      } else {
        writer.data(root);
      }
      IllegalArgumentException error =
          assertThrows(IllegalArgumentException.class, writer::execute);
      assertTrue(error.getMessage().contains("dictionary ID 42"));
      assertEquals(0, allocator.getAllocatedMemory());
    }
  }

  @Test
  void testDictionarySchemaOverride(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("source").toString();
    try (RootAllocator allocator = new RootAllocator()) {
      writeDictionaryDataset(allocator, path);
      try (Dataset dataset = Dataset.open(path, allocator)) {
        // The dictionary now has field ID 1 at position 0.
        dataset.dropColumns(List.of("plain"));
        try (LanceScanner scanner = dataset.newScan();
            ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
          scanner.exportArrowStream(stream.memoryAddress());
          List<FragmentMetadata> fragments =
              Fragment.write()
                  .datasetUri(path)
                  .allocator(allocator)
                  .data(stream)
                  .schema(dataset.getLanceSchema())
                  .mode(WriteParams.WriteMode.APPEND)
                  .execute();
          assertArrayEquals(new int[] {1}, fragments.get(0).getFiles().get(0).getFields());
        }
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testNestedDictionarySchema(boolean includeTopLevelDictionary, @TempDir Path tempDir) {
    DictionaryEncoding first = new DictionaryEncoding(0, false, new ArrowType.Int(8, true));
    DictionaryEncoding second = new DictionaryEncoding(1, false, new ArrowType.Int(32, true));
    Field child =
        new Field(
            "label",
            new FieldType(true, ArrowType.Utf8.INSTANCE, first, Map.of("key", "value")),
            null);
    Field parent = new Field("info", FieldType.nullable(ArrowType.Struct.INSTANCE), List.of(child));
    Field score =
        new Field("score", new FieldType(true, new ArrowType.Int(64, true), second), null);
    List<Field> fields = includeTopLevelDictionary ? List.of(parent, score) : List.of(parent);
    Schema schema = new Schema(fields, Map.of("source", "test"));
    try (RootAllocator allocator = new RootAllocator();
        Dataset dataset =
            Dataset.write()
                .allocator(allocator)
                .uri(tempDir.resolve("nested").toString())
                .schema(schema)
                .execute()) {
      assertEquals(0, dataset.countRows());
      assertEquals(schema, dataset.getSchema());
      assertEquals(schema, dataset.getLanceSchema().asArrowSchema());
      try (Dataset copy =
          Dataset.write()
              .allocator(allocator)
              .uri(tempDir.resolve("copy").toString())
              .schema(dataset.getSchema())
              .execute()) {
        assertEquals(schema, copy.getSchema());
      }
    }
  }

  @Test
  void testInvalidDictionaryIndexReleasesSchema() {
    DictionaryEncoding invalid = new DictionaryEncoding(0, false, new ArrowType.Int(24, true));
    Field category =
        new Field("category", new FieldType(true, ArrowType.Utf8.INSTANCE, invalid), null);
    Schema schema = new Schema(List.of(Field.nullable("plain", ArrowType.Utf8.INSTANCE), category));
    try (RootAllocator allocator = new RootAllocator()) {
      UnsupportedOperationException error =
          assertThrows(UnsupportedOperationException.class, () -> Utils.toFfi(schema, allocator));
      assertTrue(error.getMessage().contains("24"));
      assertEquals(0, allocator.getAllocatedMemory());
    }
  }

  @Test
  void testConflictingDictionaryValueTypes() {
    DictionaryEncoding encoding = new DictionaryEncoding(0, false, new ArrowType.Int(16, true));
    Field a = new Field("a", new FieldType(true, ArrowType.Utf8.INSTANCE, encoding), null);
    Field b = new Field("b", new FieldType(true, new ArrowType.Int(64, true), encoding), null);
    Schema schema = new Schema(List.of(a, b));
    try (RootAllocator allocator = new RootAllocator()) {
      IllegalArgumentException error =
          assertThrows(IllegalArgumentException.class, () -> Utils.toFfi(schema, allocator));
      assertTrue(error.getMessage().contains("dictionary ID 0"));
    }
  }

  @Test
  void testDictionarySchemaTransaction(@TempDir Path tempDir) throws IOException {
    String path = tempDir.resolve("project").toString();
    try (RootAllocator allocator = new RootAllocator()) {
      writeDictionaryDataset(allocator, path);
      try (Dataset dataset = Dataset.open(path, allocator)) {
        Schema projected = new Schema(List.of(dataset.getSchema().findField("category")));
        try (SourcedTransaction txn =
                dataset
                    .newTransactionBuilder()
                    .operation(Project.builder().schema(projected).build())
                    .build();
            Dataset committed = txn.commit();
            Transaction readBack = committed.readTransaction().orElseThrow()) {
          assertEquals(projected, committed.getSchema());
          assertEquals(projected, ((Project) readBack.operation()).schema());
          assertEquals(1, committed.getLanceSchema().fields().get(0).getId());
        }
      }
    }
  }

  @Test
  void testReplaceSchemaMetadata(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();
      assertEquals(1, dataset.version());
      Map<String, String> replaceMetadata = new HashMap<>();
      replaceMetadata.put("key1", "value1");
      replaceMetadata.put("key2", "value2");
      UpdateMap schemaMetadataReplace =
          UpdateMap.builder().updates(replaceMetadata).replace(true).build();
      dataset =
          dataset
              .newTransactionBuilder()
              .operation(
                  UpdateConfig.builder().schemaMetadataUpdates(schemaMetadataReplace).build())
              .build()
              .commit();
      assertEquals(2, dataset.version());
      Map<String, String> currentMetadata = dataset.getSchema().getCustomMetadata();
      for (String configKey : currentMetadata.keySet()) {
        assertEquals(currentMetadata.get(configKey), replaceMetadata.get(configKey));
      }
      assertEquals(replaceMetadata.size(), currentMetadata.size());

      Map<String, String> replaceConfig2 = new HashMap<>();
      replaceConfig2.put("key1", "value3");
      Map<String, String> schemaUpdates = new HashMap<>();
      schemaUpdates.put("key1", "value3");
      UpdateMap schemaMetadataUpdate =
          UpdateMap.builder().updates(schemaUpdates).replace(true).build();
      dataset =
          dataset
              .newTransactionBuilder()
              .operation(UpdateConfig.builder().schemaMetadataUpdates(schemaMetadataUpdate).build())
              .build()
              .commit();
      currentMetadata = dataset.getSchema().getCustomMetadata();
      assertEquals(3, dataset.version());
      assertEquals(1, currentMetadata.size());
      assertEquals("value3", currentMetadata.get("key1"));
    }
  }

  @Test
  void testReplaceFieldConfig(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();
      assertEquals(1, dataset.version());
      LanceField field = dataset.getLanceSchema().fields().get(0);
      Map<String, String> replaceMetadata = new HashMap<>();
      replaceMetadata.put("key1", "value1");
      replaceMetadata.put("key2", "value2");
      Map<Integer, UpdateMap> fieldMetadataUpdates = new HashMap<>();
      UpdateMap fieldUpdateMap = UpdateMap.builder().updates(replaceMetadata).replace(true).build();
      fieldMetadataUpdates.put(field.getId(), fieldUpdateMap);
      dataset =
          dataset
              .newTransactionBuilder()
              .operation(UpdateConfig.builder().fieldMetadataUpdates(fieldMetadataUpdates).build())
              .build()
              .commit();
      assertEquals(2, dataset.version());
      Map<String, String> currentMetadata = dataset.getSchema().getFields().get(0).getMetadata();
      for (String configKey : currentMetadata.keySet()) {
        assertEquals(currentMetadata.get(configKey), replaceMetadata.get(configKey));
      }
      assertEquals(replaceMetadata.size(), currentMetadata.size());

      Map<String, String> replaceConfig2 = new HashMap<>();
      replaceConfig2.put("key1", "value3");
      Map<Integer, UpdateMap> fieldMetadataUpdates2 = new HashMap<>();
      UpdateMap fieldUpdateMap2 = UpdateMap.builder().updates(replaceConfig2).replace(true).build();
      fieldMetadataUpdates2.put(field.getId(), fieldUpdateMap2);
      dataset =
          dataset
              .newTransactionBuilder()
              .operation(UpdateConfig.builder().fieldMetadataUpdates(fieldMetadataUpdates2).build())
              .build()
              .commit();
      currentMetadata = dataset.getSchema().getFields().get(0).getMetadata();
      assertEquals(3, dataset.version());
      assertEquals(1, currentMetadata.size());
      assertEquals("value3", currentMetadata.get("key1"));

      assertThrows(
          IllegalArgumentException.class,
          () -> {
            Map<Integer, UpdateMap> badUpdates = new HashMap<>();
            UpdateMap badUpdateMap =
                UpdateMap.builder().updates(replaceConfig2).replace(true).build();
            badUpdates.put(Integer.MAX_VALUE, badUpdateMap);
            dataset
                .newTransactionBuilder()
                .operation(UpdateConfig.builder().fieldMetadataUpdates(badUpdates).build())
                .build()
                .commit();
          });
      assertThrows(
          IllegalArgumentException.class,
          () -> {
            Map<Integer, UpdateMap> badUpdates2 = new HashMap<>();
            UpdateMap badUpdateMap2 =
                UpdateMap.builder().updates(replaceConfig2).replace(true).build();
            badUpdates2.put(-1, badUpdateMap2);
            dataset
                .newTransactionBuilder()
                .operation(UpdateConfig.builder().fieldMetadataUpdates(badUpdates2).build())
                .build()
                .commit();
          });
    }
  }

  @Test
  void testReadTransaction(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("read_transaction").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      // version 1, empty dataset
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        assertEquals(1, dataset.version());
        assertEquals(1, dataset.latestVersion());
        assertEquals(0, dataset.countRows());
        Transaction readTransaction =
            dataset
                .readTransaction()
                .orElseThrow(() -> new IllegalStateException("transaction is empty"));
        assertEquals(0, readTransaction.readVersion());
        assertNotNull(readTransaction.uuid());
        assertInstanceOf(Overwrite.class, readTransaction.operation());
        try (Dataset dataset2 = testDataset.write(1, 5)) {
          assertEquals(2, dataset2.version());
          assertEquals(2, dataset2.latestVersion());
          assertEquals(5, dataset2.countRows());
          readTransaction =
              dataset2
                  .readTransaction()
                  .orElseThrow(() -> new IllegalStateException("transaction is empty"));
          assertEquals(1, readTransaction.readVersion());
          assertNotNull(readTransaction.uuid());
          assertInstanceOf(Append.class, readTransaction.operation());
        }
      }
    }
  }

  @Test
  void testCommitTransactionDetachedTrue(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("testCommitTransactionDetachedTrue").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset suite = new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset base = suite.createEmptyDataset(true)) {
        assertEquals(1, base.version());
        assertEquals(1, base.latestVersion());
        assertEquals(0, base.countRows());
        long baseVersion = base.version();
        long baseLatestVersion = base.latestVersion();
        long baseRowCount = base.countRows();
        FragmentMetadata fragment = suite.createNewFragment(5);
        Append append = Append.builder().fragments(Collections.singletonList(fragment)).build();
        SourcedTransaction transaction = base.newTransactionBuilder().operation(append).build();
        try (Dataset committed = base.commitTransaction(transaction.transaction(), true, false)) {
          // Original dataset is not refreshed to the new version.
          assertEquals(baseVersion, base.version());
          assertEquals(baseRowCount, base.countRows());

          // Latest version should not change.
          assertEquals(base.latestVersion(), baseLatestVersion);

          // Committed dataset has a detached version.
          assertNotEquals(baseVersion + 1, committed.version());
          assertNotEquals(committed.version(), committed.latestVersion());
          assertEquals(baseRowCount + 5, committed.countRows());
        }
      }
    }
  }

  @Test
  void testCommitTransactionDetachedTrueOnV1ManifestThrowsUnsupported(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("commitTransactionDetachedTrueOnV1").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset suite = new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = suite.createEmptyDataset()) {
        List<Version> versionsBefore = dataset.listVersions();
        long versionIdBefore = versionsBefore.get(0).getId();

        FragmentMetadata fragment = suite.createNewFragment(3);
        Append append = Append.builder().fragments(Collections.singletonList(fragment)).build();
        SourcedTransaction transaction = dataset.newTransactionBuilder().operation(append).build();
        UnsupportedOperationException ex =
            assertThrows(
                UnsupportedOperationException.class,
                () -> dataset.commitTransaction(transaction.transaction(), true, false));

        // Error should indicate detached commits are not supported on v1 manifests.
        assertNotNull(ex.getMessage());
        assertTrue(ex.getMessage().toLowerCase().contains("detached"));

        // Dataset state should remain unchanged after the failed detached commit.
        assertEquals(1, dataset.version());
        assertEquals(1, dataset.latestVersion());
        assertEquals(0, dataset.countRows());
        List<Version> versionsAfter = dataset.listVersions();
        assertEquals(1, versionsAfter.size());
        assertEquals(versionIdBefore, versionsAfter.get(0).getId());
      }
    }
  }

  @Test
  void testEnableStableRowIds(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("enable_stable_row_ids").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset =
          testDataset.createDatasetWithWriteParams(
              new WriteParams.Builder().withEnableStableRowIds(true).build())) {
        // Step1: write two fragments
        FragmentMetadata frag1 = testDataset.createNewFragment(10);
        FragmentMetadata frag2 = testDataset.createNewFragment(10);

        SourcedTransaction.Builder builder = new SourcedTransaction.Builder(dataset);
        Append append = Append.builder().fragments(Arrays.asList(frag1, frag2)).build();
        SourcedTransaction transaction =
            builder.operation(append).readVersion(dataset.version()).build();

        // Step2: if move-stable-rowid is enabled, the rowids of new fragments should be
        // consecutive.
        try (Dataset newDataset = transaction.commit()) {
          assertEquals(2, newDataset.version());

          LanceScanner scanner =
              newDataset.newScan(
                  new ScanOptions.Builder()
                      .withRowId(true)
                      // load data in one batch
                      .batchSize(20)
                      .fragmentIds(Arrays.asList(0, 1))
                      .build());

          try (ArrowReader reader = scanner.scanBatches()) {
            List<Long> rowIds = new ArrayList<>();
            while (reader.loadNextBatch()) {
              VectorSchemaRoot root = reader.getVectorSchemaRoot();
              UInt8Vector rowidVec = (UInt8Vector) (root.getVector("_rowid"));
              for (int i = 0; i < rowidVec.getValueCount(); i++) {
                rowIds.add(rowidVec.get(i));
              }
            }

            assertEquals(20, rowIds.size());

            // rowids should be consecutive even across fragments
            Collections.sort(rowIds);
            for (int i = 0; i < rowIds.size() - 1; i++) {
              assertEquals(rowIds.get(i) + 1, (long) rowIds.get(i + 1));
            }
          }
        }
      }
    }
  }

  @Test
  void testHasStableRowIds(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("uses_stable_row_ids").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      // Dataset created without stable row IDs
      try (Dataset ds = testDataset.createEmptyDataset()) {
        assertFalse(ds.hasStableRowIds());
      }
    }

    String datasetPathWithRowIds = tempDir.resolve("uses_stable_row_ids_enabled").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPathWithRowIds);

      // Dataset created with stable row IDs
      try (Dataset ds =
          testDataset.createDatasetWithWriteParams(
              new WriteParams.Builder().withEnableStableRowIds(true).build())) {
        assertTrue(ds.hasStableRowIds());
      }
    }
  }

  @Test
  void testMigrateToStableRowIds(@TempDir Path tempDir) {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("migrate").toString());
      testDataset.createEmptyDataset().close();
      testDataset.write(1, 5).close();
      try (Dataset ds = testDataset.write(2, 5)) {
        assertFalse(ds.hasStableRowIds());

        ds.migrateToStableRowIds();
        assertTrue(ds.hasStableRowIds());
        assertEquals(10, ds.countRows());

        // A second call is a no-op and commits no new version.
        long version = ds.version();
        ds.migrateToStableRowIds();
        assertEquals(version, ds.version());
      }
    }
  }

  @Test
  void testGetRowAddresses(@TempDir Path tempDir) throws IOException {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("stable").toString());
      dataset =
          testDataset.createDatasetWithWriteParams(
              new WriteParams.Builder().withEnableStableRowIds(true).build());
      testDataset.write(1, 5).close();
      try (Dataset ds = testDataset.write(2, 5)) {
        // Row ids 0-4 live in the first fragment and 5-9 in the second.
        long second = ds.getFragments().get(1).getId();
        assertEquals(
            Arrays.asList(second << 32 | 2, null), ds.getRowAddresses(Arrays.asList(7L, 99L)));

        // Compaction moves every row into one new fragment but keeps its id; deleted rows
        // (ids 2 and 7 hold id = 2) no longer resolve.
        ds.compact();
        ds.delete("id = 2");
        assertEquals(1, ds.getFragments().size());
        long compacted = ds.getFragments().get(0).getId();
        assertEquals(
            Arrays.asList(compacted << 32 | 8, null, compacted << 32 | 1, compacted << 32 | 8),
            ds.getRowAddresses(Arrays.asList(8L, 7L, 1L, 8L)));
        assertEquals(Collections.emptyList(), ds.getRowAddresses(Collections.emptyList()));
      }
    }

    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("plain").toString());
      testDataset.createEmptyDataset().close();
      try (Dataset ds = testDataset.write(1, 5)) {
        // Without stable row ids a row id is its address, so ids pass through unchanged.
        List<Long> ids = Arrays.asList(3L, 1L << 32 | 9);
        assertEquals(ids, ds.getRowAddresses(ids));
      }
    }

    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      String datasetPath = tempDir.resolve("deletion-io").toString();
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset
          .createDatasetWithWriteParams(
              new WriteParams.Builder().withEnableStableRowIds(true).build())
          .close();
      testDataset.write(1, 5).close();

      Path deletionFile;
      try (Dataset ds = testDataset.write(2, 5)) {
        ds.delete("id = 2");
        Fragment fragment = ds.getFragments().get(0);
        DeletionFile deletion = fragment.metadata().getDeletionFile();
        assertNotNull(deletion);
        String relativePath = deletion.getRelativePath(fragment.getId());
        assertNotNull(relativePath);
        deletionFile = Path.of(datasetPath).resolve(relativePath);
      }

      assertTrue(Files.deleteIfExists(deletionFile), "deletion file should exist");

      try (Dataset ds = Dataset.open().allocator(allocator).uri(datasetPath).build()) {
        // A cold empty lookup must return before loading row-id metadata or deletion files.
        assertEquals(Collections.emptyList(), ds.getRowAddresses(Collections.emptyList()));
        IOException error =
            assertThrows(
                IOException.class, () -> ds.getRowAddresses(Collections.singletonList(0L)));
        assertTrue(error.getMessage().contains("_deletions"), error.getMessage());
      }
    }
  }

  @Test
  void testCompact(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      // Write data to create multiple small fragments for compaction
      try (Dataset dataset2 = testDataset.write(1, 10)) {
        assertEquals(10, dataset2.countRows());
        long initialVersion = dataset2.version();

        // Test compact with default options
        dataset2.compact();

        // Verify data integrity - row count should remain the same
        assertEquals(10, dataset2.countRows());

        // Version may or may not increase depending on whether compaction was needed
        assertTrue(dataset2.version() >= initialVersion);

        // Test compact with custom options
        CompactionOptions customOptions =
            CompactionOptions.builder()
                .withTargetRowsPerFragment(20)
                .withMaxRowsPerGroup(1024)
                .withMaterializeDeletions(true)
                .withMaterializeDeletionsThreshold(0.1f)
                .build();

        long preCustomCompactVersion = dataset2.version();
        dataset2.compact(customOptions);

        // Verify data integrity after custom compaction
        assertEquals(10, dataset2.countRows());

        // Test that CompactionOptions getters work correctly
        assertEquals(20, customOptions.getTargetRowsPerFragment().get());
        assertEquals(1024, customOptions.getMaxRowsPerGroup().get());
        assertEquals(0.1f, customOptions.getMaterializeDeletionsThreshold().get(), 0.001f);
        assertFalse(customOptions.getMaxBytesPerFile().isPresent());
      }
    }
  }

  @Test
  void testCompactWithDeletions(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      // Write data and then delete some rows to test deletion materialization
      try (Dataset dataset2 = testDataset.write(1, 20)) {
        assertEquals(20, dataset2.countRows());

        // Delete some rows to create deletions for materialization
        dataset2.delete("id < 5");
        assertEquals(15, dataset2.countRows());

        long versionBeforeCompact = dataset2.version();

        // Compact with deletion materialization
        CompactionOptions options =
            CompactionOptions.builder()
                .withMaterializeDeletions(true)
                .withMaterializeDeletionsThreshold(0.2f) // 20% threshold
                .build();

        dataset2.compact(options);

        // Verify that compaction happened
        assertTrue(dataset2.version() > versionBeforeCompact);

        // Verify data integrity - should still have 15 rows after compaction
        assertEquals(15, dataset2.countRows());

        // Verify deleted rows are still gone
        assertEquals(0, dataset2.countRows("id < 5"));
        assertEquals(15, dataset2.countRows("id >= 5"));
      }
    }
  }

  @Test
  void testCompactWithMaxBytesAndBatchSize(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      // Write larger dataset to test maxBytesPerFile and batchSize
      try (Dataset dataset2 = testDataset.write(1, 50)) {
        assertEquals(50, dataset2.countRows());
        long initialVersion = dataset2.version();

        // Test compact with maxBytesPerFile and batchSize options
        CompactionOptions options =
            CompactionOptions.builder()
                .withTargetRowsPerFragment(100)
                .withMaxBytesPerFile(1024 * 1024) // 1MB limit
                .withBatchSize(10) // Process 10 rows at a time
                .withNumThreads(2) // Use 2 threads
                .withMaterializeDeletions(false)
                .withDeferIndexRemap(true)
                .build();

        dataset2.compact(options);

        // Verify data integrity (compaction may or may not create new version)
        assertTrue(dataset2.version() >= initialVersion);

        // Verify data integrity
        assertEquals(50, dataset2.countRows());

        // Test that all options are set correctly
        assertEquals(100, options.getTargetRowsPerFragment().get());
        assertTrue(options.getMaxBytesPerFile().isPresent());
        assertEquals(1024 * 1024, options.getMaxBytesPerFile().get().intValue());
        assertTrue(options.getBatchSize().isPresent());
        assertEquals(10, options.getBatchSize().get().intValue());
        assertTrue(options.getNumThreads().isPresent());
        assertEquals(2, options.getNumThreads().get().intValue());
        assertFalse(options.getMaterializeDeletions().get());
        assertTrue(options.getDeferIndexRemap().get());
      }
    }
  }

  @Test
  void testMultipleCompactions(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      // Write initial data
      try (Dataset dataset2 = testDataset.write(1, 30)) {
        assertEquals(30, dataset2.countRows());
        long version1 = dataset2.version();

        // First compaction with default options
        dataset2.compact();
        long version2 = dataset2.version();
        assertTrue(version2 >= version1);
        assertEquals(30, dataset2.countRows());

        // Delete some rows
        dataset2.delete("id < 10");
        assertEquals(20, dataset2.countRows());
        long version3 = dataset2.version();
        assertTrue(version3 > version2);

        // Second compaction with deletion materialization
        CompactionOptions deletionOptions =
            CompactionOptions.builder()
                .withMaterializeDeletions(true)
                .withMaterializeDeletionsThreshold(0.3f)
                .build();

        dataset2.compact(deletionOptions);
        long version4 = dataset2.version();
        assertTrue(version4 > version3);
        assertEquals(20, dataset2.countRows());

        // Verify deleted rows are still gone
        assertEquals(0, dataset2.countRows("id < 10"));

        // Third compaction with different target fragment size
        CompactionOptions fragmentOptions =
            CompactionOptions.builder()
                .withTargetRowsPerFragment(5)
                .withMaxRowsPerGroup(512)
                .build();

        dataset2.compact(fragmentOptions);
        long version5 = dataset2.version();
        assertTrue(version5 >= version4);
        assertEquals(20, dataset2.countRows());

        // Verify multiple compactions preserve data integrity
        assertEquals(0, dataset2.countRows("id < 10"));
        assertEquals(20, dataset2.countRows("id >= 10"));

        // Verify we can still query the data correctly
        assertEquals(10, dataset2.countRows("id >= 10 AND id < 20"));
        assertEquals(10, dataset2.countRows("id >= 20"));
      }
    }
  }

  @Test
  void testCompactWithAllOptions(@TempDir Path tempDir) {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      // Write data and create some deletions
      try (Dataset dataset2 = testDataset.write(1, 25)) {
        assertEquals(25, dataset2.countRows());

        // Delete some rows to test deletion materialization
        dataset2.delete("id % 5 = 0"); // Delete every 5th row
        assertEquals(20, dataset2.countRows()); // Should have 20 rows left

        long versionBeforeCompact = dataset2.version();

        // Test compaction with all options set
        CompactionOptions allOptions =
            CompactionOptions.builder()
                .withTargetRowsPerFragment(15)
                .withMaxRowsPerGroup(256)
                .withMaxBytesPerFile(512 * 1024) // 512KB
                .withMaterializeDeletions(true)
                .withMaterializeDeletionsThreshold(0.15f) // 15% threshold
                .withNumThreads(1)
                .withBatchSize(5)
                .withDeferIndexRemap(false)
                .build();

        dataset2.compact(allOptions);

        // Verify compaction occurred
        assertTrue(dataset2.version() > versionBeforeCompact);
        assertEquals(20, dataset2.countRows());

        // Verify deleted rows remain deleted
        assertEquals(0, dataset2.countRows("id % 5 = 0"));
        assertEquals(20, dataset2.countRows("id % 5 != 0"));

        // Verify all CompactionOptions settings are preserved
        assertEquals(15, allOptions.getTargetRowsPerFragment().get());
        assertEquals(256, allOptions.getMaxRowsPerGroup().get());
        assertTrue(allOptions.getMaxBytesPerFile().isPresent());
        assertEquals(512 * 1024, allOptions.getMaxBytesPerFile().get().intValue());
        assertTrue(allOptions.getMaterializeDeletions().get());
        assertEquals(0.15f, allOptions.getMaterializeDeletionsThreshold().get(), 0.001f);
        assertTrue(allOptions.getNumThreads().isPresent());
        assertEquals(1, allOptions.getNumThreads().get().intValue());
        assertTrue(allOptions.getBatchSize().isPresent());
        assertEquals(5, allOptions.getBatchSize().get().intValue());
        assertFalse(allOptions.getDeferIndexRemap().get());
      }
    }
  }

  /**
   * This method must be aligned with the implementation in <a
   * href="https://github.com/lancedb/lance/blob/main/rust/lance-table/src/io/manifest.rs#L95-L96">...</a>
   */
  public ByteBuffer readManifest(Path filePath) throws IOException {
    byte[] fileBytes = Files.readAllBytes(filePath);
    int fileSize = fileBytes.length;

    // Basic file size validation
    if (fileSize < 16) {
      throw new IllegalArgumentException("File too small");
    }

    // Read the last 16 bytes of the file to get metadata
    // Structure: [manifest_pos (8 bytes)][magic (8 bytes)]
    ByteBuffer tailBuffer = ByteBuffer.wrap(fileBytes, fileSize - 16, 16);
    tailBuffer.order(ByteOrder.LITTLE_ENDIAN);
    long manifestPos = tailBuffer.getLong(); // Read manifest start position
    // Magic number bytes are read but not validated, we simply skip over them
    tailBuffer.getLong(); // This reads and skips the 8-byte magic number

    // Remove strict validation since file_size can be larger than manifest_size
    // due to index and transaction metadata at the beginning of the file
    // Only ensure manifestPos is not negative and doesn't cause overflow
    if (manifestPos < 0 || manifestPos >= Integer.MAX_VALUE) {
      throw new IllegalArgumentException("Invalid manifest position: " + manifestPos);
    }

    int manifestStart = (int) manifestPos;

    // Verify we have enough data for the length field
    if (manifestStart + 4 > fileSize) {
      throw new IllegalArgumentException("Manifest position beyond file bounds");
    }

    // Calculate the actual length of the protobuf data
    // The structure is: [4-byte length][protobuf data][8-byte manifest_pos][8-byte magic]
    byte[] trimmedManifest =
        Arrays.copyOfRange(fileBytes, manifestStart + 4, fileBytes.length - 16);
    ByteBuffer manifestBuffer = ByteBuffer.allocateDirect(trimmedManifest.length);
    manifestBuffer.put(trimmedManifest);
    manifestBuffer.flip();
    return manifestBuffer;
  }

  @Test
  void testShallowClone(@TempDir Path tempDir) {
    String srcPath = tempDir.resolve("shallow_clone_version_src").toString();
    String dstPathByVersion = tempDir.resolve("shallow_clone_version_dst").toString();
    String dstPathByTag = tempDir.resolve("shallow_clone_tag_dst").toString();

    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      // Prepare a simple source dataset with some rows
      TestUtils.SimpleTestDataset suite = new TestUtils.SimpleTestDataset(allocator, srcPath);
      try (Dataset empty = suite.createEmptyDataset()) {
        assertEquals(1, empty.version());
      }

      try (Dataset src = suite.write(1, 5)) { // write 5 rows -> version 2
        assertEquals(2, src.version());
        long srcRowCount = src.countRows();
        Schema srcSchema = src.getSchema();

        // shallow clone by version
        try (Dataset clone = src.shallowClone(dstPathByVersion, Ref.ofMain(src.version()))) {
          // Validate the version cloned dataset
          assertNotNull(clone);
          assertEquals(dstPathByVersion, clone.uri());
          assertEquals(srcSchema.getFields(), clone.getSchema().getFields());
          assertEquals(srcRowCount, clone.countRows());
        }

        // Ensure the dataset at targetPath can be opened successfully
        try (Dataset opened =
            Dataset.open(allocator, dstPathByVersion, new ReadOptions.Builder().build())) {
          assertNotNull(opened);
          assertEquals(srcSchema.getFields(), opened.getSchema().getFields());
          assertEquals(srcRowCount, opened.countRows());
        }

        // shallow clone by tag
        src.tags().create("tag", src.version());
        try (Dataset clone = src.shallowClone(dstPathByTag, Ref.ofTag("tag"))) {
          // Validate the tag cloned dataset
          assertNotNull(clone);
          assertEquals(dstPathByTag, clone.uri());
          assertEquals(srcSchema.getFields(), clone.getSchema().getFields());
          assertEquals(srcRowCount, clone.countRows());
        }

        // Ensure the dataset at targetPath can be opened successfully
        try (Dataset opened =
            Dataset.open(allocator, dstPathByTag, new ReadOptions.Builder().build())) {
          assertNotNull(opened);
          assertEquals(srcSchema.getFields(), opened.getSchema().getFields());
          assertEquals(srcRowCount, opened.countRows());
        }
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testCreateBranchDataset(boolean callerOwnsResources, @TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("table").toString();
    try (BufferAllocator allocator = new RootAllocator();
        Session session = Session.builder().build()) {
      TestUtils.SimpleTestDataset suite = new TestUtils.SimpleTestDataset(allocator, path);
      try (Dataset empty = suite.createEmptyDataset()) {
        Append append = Append.builder().fragments(suite.createNewFragment(4, 2)).build();
        empty.newTransactionBuilder().operation(append).build().commit().close();
      }
      OpenDatasetBuilder open = Dataset.open().uri(path);
      if (callerOwnsResources) {
        open.allocator(allocator).session(session);
      }
      try (Dataset parent = open.build();
          Dataset branch =
              callerOwnsResources
                  ? parent.createBranch("dev", Ref.ofMain(), Map.of("allow_http", "true"))
                  : parent.createBranch("dev", Ref.ofMain())) {
        Session branchSession = branch.session();
        assertNotNull(branchSession, "expected an initialized branch session");
        assertEquals(suite.getSchema(), branch.getSchema());
        try (Dataset sibling = open.build()) {
          assertEquals(suite.getSchema(), sibling.getSchema());
        }
        assertEquals(suite.getSchema(), parent.getSchema());
        BufferAllocator branchAllocator = branch.allocator();
        if (callerOwnsResources) {
          assertSame(allocator, branchAllocator);
        }
        try (LanceScanner scanner = branch.newScan();
            ArrowReader reader = scanner.scanBatches()) {
          parent.close();
          int rows = 0;
          while (reader.loadNextBatch()) {
            IntVector ids = (IntVector) reader.getVectorSchemaRoot().getVector("id");
            for (int i = 0; i < ids.getValueCount(); i++) {
              assertEquals(rows, ids.get(i));
              rows++;
            }
          }
          assertEquals(4, rows);
          assertTrue(branchSession.sizeBytes() >= 0);
        }
        branch.close();
        assertTrue(branchSession.isClosed());
        if (!callerOwnsResources) {
          assertThrows(IllegalStateException.class, branchAllocator::assertOpen);
        }
      }
      allocator.assertOpen();
      assertFalse(session.isClosed());
    }
  }

  @ParameterizedTest
  @CsvSource({"false,false", "true,false", "false,true", "true,true"})
  void testCreateBranchFromCheckout(
      boolean closeBranchFirst, boolean callerOwnsAllocator, @TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("table").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset suite = new TestUtils.SimpleTestDataset(allocator, path);
      try (Dataset empty = suite.createEmptyDataset()) {
        suite.write(empty.version(), 2).close();
      }
      OpenDatasetBuilder open = Dataset.open().uri(path);
      if (callerOwnsAllocator) {
        open.allocator(allocator);
      }
      try (Dataset parent = open.build();
          Dataset checkout = parent.checkoutVersion(parent.version());
          Dataset branch = checkout.createBranch("dev", Ref.ofMain())) {
        BufferAllocator checkoutAllocator = checkout.allocator();
        BufferAllocator branchAllocator = branch.allocator();
        Dataset readerSource = closeBranchFirst ? checkout : branch;
        try (LanceScanner scanner = readerSource.newScan();
            ArrowReader reader = scanner.scanBatches()) {
          parent.close();
          (closeBranchFirst ? branch : checkout).close();
          if (callerOwnsAllocator) {
            readerSource.close();
          }
          assertTrue(reader.loadNextBatch());
          assertEquals(2, reader.getVectorSchemaRoot().getRowCount());
          IntVector ids = (IntVector) reader.getVectorSchemaRoot().getVector("id");
          assertEquals(0, ids.get(0));
          assertEquals(1, ids.get(1));
          assertFalse(reader.loadNextBatch());
        }
        readerSource.close();
        if (callerOwnsAllocator) {
          assertSame(allocator, checkoutAllocator);
          assertSame(allocator, branchAllocator);
          allocator.assertOpen();
        } else {
          assertThrows(IllegalStateException.class, checkoutAllocator::assertOpen);
          assertThrows(IllegalStateException.class, branchAllocator::assertOpen);
        }
      }
    }
  }

  @ParameterizedTest
  @CsvSource({"false,false", "true,false", "false,true", "true,true"})
  void testFragmentCommitDataset(boolean overwrite, boolean callerOwnsAllocator, @TempDir Path dir)
      throws Exception {
    String path = dir.resolve("table").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset suite = new TestUtils.SimpleTestDataset(allocator, path);
      suite.createEmptyDataset().close();
      List<FragmentMetadata> fragments = suite.createNewFragment(4, 2);
      Optional<Long> version = Optional.of(1L);
      Dataset committed;
      if (callerOwnsAllocator) {
        FragmentOperation operation =
            overwrite
                ? new FragmentOperation.Overwrite(fragments, suite.getSchema())
                : new FragmentOperation.Append(fragments);
        committed = Dataset.commit(allocator, path, operation, version);
      } else if (overwrite) {
        try (ArrowSchema schema = ArrowSchema.allocateNew(allocator)) {
          Data.exportSchema(allocator, suite.getSchema(), null, schema);
          committed =
              Dataset.commitOverwrite(path, schema.memoryAddress(), version, fragments, Map.of());
        }
      } else {
        committed = Dataset.commitAppend(path, version, fragments, Map.of());
      }
      BufferAllocator resultAllocator = committed.allocator();
      Session session = committed.session();
      try (committed) {
        assertEquals(suite.getSchema(), committed.getSchema());
        assertNotNull(session);
        assertFalse(session.isClosed());
        if (callerOwnsAllocator) {
          assertSame(allocator, resultAllocator);
        }
        try (LanceScanner scanner = committed.newScan()) {
          suite.validateScanResults(committed, scanner, 4, 2, 0);
        }
      }
      assertTrue(session.isClosed());
      allocator.assertOpen();
      if (!callerOwnsAllocator) {
        assertThrows(IllegalStateException.class, resultAllocator::assertOpen);
      }
    }
  }

  @Test
  void testCustomFragmentCommitAllocator(@TempDir Path dir) throws Exception {
    String path = dir.resolve("table").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset suite = new TestUtils.SimpleTestDataset(allocator, path);
      suite.createEmptyDataset().close();
      List<FragmentMetadata> fragments = suite.createNewFragment(2, 1);
      class DirectAppend extends FragmentOperation {
        BufferAllocator commitAllocator;
        LanceScanner scanner;
        ArrowReader reader;

        @Override
        public Dataset commit(
            BufferAllocator caller,
            String uri,
            Optional<Long> version,
            Map<String, String> options) {
          Dataset.commitAppend(uri, version, fragments, options).close();
          Dataset result = Dataset.open(uri);
          commitAllocator = result.allocator();
          scanner = result.newScan();
          reader = scanner.scanBatches();
          try {
            assertTrue(reader.loadNextBatch());
          } catch (IOException e) {
            throw new UncheckedIOException(e);
          }
          return result;
        }
      }
      DirectAppend operation = new DirectAppend();
      try (Dataset result = Dataset.commit(allocator, path, operation, Optional.of(1L));
          Dataset branch = result.createBranch("dev", Ref.ofMain());
          Dataset checkout = result.checkoutVersion(result.version())) {
        assertEquals(2L, result.version());
        assertSame(allocator, result.allocator());
        assertSame(allocator, branch.allocator());
        assertSame(allocator, checkout.allocator());
        try (LanceScanner scanner = operation.scanner;
            ArrowReader reader = operation.reader) {
          assertEquals(0, reader.getVectorSchemaRoot().getVector("id").getObject(0));
          assertTrue(reader.loadNextBatch());
          assertEquals(1, reader.getVectorSchemaRoot().getVector("id").getObject(0));
          assertFalse(reader.loadNextBatch());
        }
        result.close();
        assertThrows(IllegalStateException.class, operation.commitAllocator::assertOpen);
        try (LanceScanner scanner = branch.newScan()) {
          suite.validateScanResults(branch, scanner, 2, 1, 0);
        }
      }
      allocator.assertOpen();
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testCreateBranchFromCommit(boolean nativeCommit, @TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("table").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset suite = new TestUtils.SimpleTestDataset(allocator, path);
      suite.createEmptyDataset().close();
      List<FragmentMetadata> fragments = suite.createNewFragment(4, 2);
      try (Dataset parent = Dataset.open().uri(path).build();
          Transaction update =
              new Transaction.Builder()
                  .readVersion(parent.version())
                  .operation(Append.builder().fragments(fragments).build())
                  .build();
          Dataset committed =
              nativeCommit
                  ? Dataset.commitAppend(path, Optional.of(parent.version()), fragments, Map.of())
                  : new CommitBuilder(parent).execute(update);
          Dataset branch = committed.createBranch("dev", Ref.ofMain());
          Dataset checkout = branch.checkoutVersion(branch.version())) {
        if (!nativeCommit) {
          assertSame(parent.allocator(), committed.allocator());
        }
        BufferAllocator branchAllocator = branch.allocator();
        assertNotSame(parent.allocator(), branchAllocator);
        committed.close();
        parent.close();
        assertEquals(suite.getSchema(), branch.getSchema());
        branch.close();
        try (LanceScanner scanner = checkout.newScan()) {
          suite.validateScanResults(checkout, scanner, 4, 2, 0);
        }
        checkout.close();
        assertThrows(IllegalStateException.class, branchAllocator::assertOpen);
      }
    }
  }

  @Test
  void testCreateBranchConfig(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("table").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset suite = new TestUtils.SimpleTestDataset(allocator, path);
      try (Dataset empty = suite.createEmptyDataset()) {
        suite.write(empty.version(), 2).close();
      }
      try (Dataset parent = Dataset.open().uri(path).build();
          Dataset branch = parent.createBranch("dev", Ref.ofMain());
          LanceScanner scanner = branch.newScan();
          ArrowReader reader = scanner.scanBatches()) {
        Session branchSession = branch.session();
        long version = branch.version();
        branch.updateConfig(Map.of("key", "value"));
        assertEquals("value", branch.getConfig().get("key"));
        branch.deleteConfigKeys(Collections.singleton("key"));
        assertFalse(branch.getConfig().containsKey("key"));
        assertEquals(version + 2, branch.version());
        assertSame(branchSession, branch.session());
        assertFalse(branchSession.isClosed());
        assertEquals(suite.getSchema(), branch.getSchema());
        assertTrue(reader.loadNextBatch());
        assertEquals(2, reader.getVectorSchemaRoot().getRowCount());
      }
    }
  }

  @Test
  void testDeepCloneAllowsSourceReads(@TempDir Path tempDir) throws Exception {
    HttpServer target = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
    CountDownLatch requestStarted = new CountDownLatch(1);
    CountDownLatch releaseRequest = new CountDownLatch(1);
    target.createContext(
        "/",
        exchange -> {
          requestStarted.countDown();
          try {
            releaseRequest.await();
            exchange.sendResponseHeaders(403, -1);
          } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
          } finally {
            exchange.close();
          }
        });
    target.start();
    ExecutorService executor = Executors.newFixedThreadPool(2);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset source =
            new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("src").toString())
                .createEmptyDataset()) {
      Map<String, String> options =
          Map.of(
              "aws_endpoint", "http://127.0.0.1:" + target.getAddress().getPort(),
              "allow_http", "true",
              "aws_region", "us-east-1",
              "client_max_retries", "0",
              "aws_access_key_id", "test",
              "aws_secret_access_key", "test");
      Future<Dataset> clone =
          executor.submit(() -> source.deepClone("s3://bucket/clone", Ref.ofMain(), options));
      try {
        assertTrue(requestStarted.await(10, TimeUnit.SECONDS), "clone did not reach destination");
        Future<Long> rows = executor.submit(() -> source.countRows());
        assertEquals(0L, rows.get(5, TimeUnit.SECONDS).longValue());
      } finally {
        releaseRequest.countDown();
      }
      ExecutionException failure =
          assertThrows(ExecutionException.class, () -> clone.get(10, TimeUnit.SECONDS));
      assertTrue(failure.getCause().getMessage().contains("403"), failure::toString);
    } finally {
      releaseRequest.countDown();
      executor.shutdownNow();
      target.stop(0);
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testDeepClone(boolean callerOwnsResources, @TempDir Path tempDir) throws Exception {
    String srcPath = tempDir.resolve("deep_clone_src").toString();
    String dstPath = tempDir.resolve("deep_clone_dst").toString();

    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Session session = Session.builder().build()) {
      TestUtils.SimpleTestDataset suite = new TestUtils.SimpleTestDataset(allocator, srcPath);
      try (Dataset empty = suite.createEmptyDataset()) {
        assertEquals(1, empty.version());
      }

      suite.write(1, 5).close();
      OpenDatasetBuilder open = Dataset.open().uri(srcPath);
      if (callerOwnsResources) {
        open.allocator(allocator).session(session);
      }
      try (Dataset src = open.build()) {
        BufferAllocator cloneAllocator;
        Session cloneSession;
        try (Dataset clone = src.deepClone(dstPath, Ref.ofMain(src.version()))) {
          assertEquals(dstPath, clone.uri());
          cloneSession = clone.session();
          assertNotNull(cloneSession);
          cloneAllocator = clone.allocator();
          try (Dataset checkout = clone.checkoutVersion(clone.version())) {
            assertTrue(cloneSession.isSameAs(checkout.session()));
          }
          if (callerOwnsResources) {
            assertSame(allocator, cloneAllocator);
          }
          src.close();
          assertEquals(suite.getSchema().getFields(), clone.getSchema().getFields());
          assertEquals(5, clone.countRows());
        }
        assertTrue(cloneSession.isClosed());
        if (callerOwnsResources) {
          allocator.assertOpen();
          assertFalse(session.isClosed());
        } else {
          assertThrows(IllegalStateException.class, cloneAllocator::assertOpen);
        }

        // A deep clone owns its data files, unlike a shallow clone that references the source.
        try (Stream<Path> files = Files.walk(Path.of(dstPath, "data"))) {
          assertTrue(files.anyMatch(file -> file.toString().endsWith(".lance")));
        }
        try (Dataset opened = Dataset.open(allocator, dstPath, new ReadOptions.Builder().build())) {
          assertEquals(5, opened.countRows());
        }
      }
    }
  }

  @Test
  void testBranches(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("testBranches").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset suite = new TestUtils.SimpleTestDataset(allocator, datasetPath);

      try (Dataset mainV1 = suite.createEmptyDataset()) {
        assertEquals(1, mainV1.version());

        // Step 1. write to main dataset, 5 rows -> main:2
        try (Dataset mainV2 = suite.write(1, 5)) {
          assertEquals(2, mainV2.version());
          assertEquals(5, mainV2.countRows());

          // Step2. create branch2 based on main:2
          try (Dataset branch1V2 = mainV2.createBranch("branch1", Ref.ofMain(2))) {
            assertEquals(2, branch1V2.version());

            // Write batch B on branch1: 3 rows -> global@3
            FragmentMetadata fragB = suite.createNewFragment(3);
            Append appendB = Append.builder().fragments(Collections.singletonList(fragB)).build();
            try (Dataset branch1V3 =
                branch1V2.newTransactionBuilder().operation(appendB).build().commit()) {
              assertEquals(3, branch1V3.version());
              assertEquals(8, branch1V3.countRows()); // A(5) + B(3)

              // Step 3. Create branch2 based on branch1's latest version (simulate tag 't1')
              mainV1.tags().create("tag", Ref.ofBranch("branch1", 3));

              try (Dataset branch2V3 = branch1V2.createBranch("branch2", Ref.ofTag("tag"))) {
                assertEquals(3, branch2V3.version());
                assertEquals(8, branch2V3.countRows()); // A(5) + B(3)

                // Step 4. Write batch C on branch2: 2 rows -> branch2:4
                FragmentMetadata fragC = suite.createNewFragment(2);
                Append appendC =
                    Append.builder().fragments(Collections.singletonList(fragC)).build();
                try (Dataset branch2V4 =
                    branch2V3.newTransactionBuilder().operation(appendC).build().commit()) {
                  assertEquals(4, branch2V4.version());
                  assertEquals(10, branch2V4.countRows()); // A(5) + B(3) + C(2)

                  // Step 5. Validate branch listing metadata;
                  // delete branch1;
                  // validate listing again
                  List<Branch> branches = branch2V4.branches().list();
                  Optional<Branch> b1 =
                      branches.stream().filter(b -> b.getName().equals("branch1")).findFirst();
                  Optional<Branch> b2 =
                      branches.stream().filter(b -> b.getName().equals("branch2")).findFirst();
                  assertTrue(b1.isPresent(), "branch1 should be listed");
                  assertTrue(b2.isPresent(), "branch2 should be listed");
                  Branch branch1Meta = b1.get();
                  Branch branch2Meta = b2.get();

                  // Metadata fields and consistency checks
                  assertEquals("branch1", branch1Meta.getName());
                  assertEquals(2, branch1Meta.getParentVersion());
                  assertFalse(branch1Meta.getParentBranch().isPresent());
                  assertEquals(1, branch1Meta.getBranchIdentifier().size());
                  assertEquals(2, branch1Meta.getBranchIdentifier().get(0).getVersion());
                  assertFalse(branch1Meta.getBranchIdentifier().get(0).getUuid().isEmpty());
                  assertTrue(branch1Meta.getCreateAt() > 0);
                  assertTrue(branch1Meta.getManifestSize() > 0);
                  assertEquals(Collections.emptyMap(), branch1Meta.getMetadata());
                  mainV2
                      .branches()
                      .replaceMetadata("branch1", Map.of("description", "long-lived branch"));
                  branches = branch2V4.branches().list();
                  b1 = branches.stream().filter(b -> b.getName().equals("branch1")).findFirst();
                  assertTrue(b1.isPresent());
                  assertEquals(Map.of("description", "long-lived branch"), b1.get().getMetadata());
                  mainV2.branches().replaceMetadata("branch1", Collections.emptyMap());
                  branches = branch2V4.branches().list();
                  b1 = branches.stream().filter(b -> b.getName().equals("branch1")).findFirst();
                  assertTrue(b1.isPresent());
                  assertEquals(Collections.emptyMap(), b1.get().getMetadata());

                  assertEquals("branch2", branch2Meta.getName());
                  assertTrue(branch2Meta.getParentBranch().isPresent());
                  assertEquals("branch1", branch2Meta.getParentBranch().get());
                  assertEquals(2, branch2Meta.getBranchIdentifier().size());
                  assertEquals(
                      branch1Meta.getBranchIdentifier().get(0),
                      branch2Meta.getBranchIdentifier().get(0));
                  assertEquals(3, branch2Meta.getBranchIdentifier().get(1).getVersion());
                  assertFalse(branch2Meta.getBranchIdentifier().get(1).getUuid().isEmpty());
                  assertEquals(3, branch2Meta.getParentVersion());
                  assertTrue(branch2Meta.getCreateAt() > 0);
                  assertTrue(branch2Meta.getManifestSize() > 0);

                  // Delete branch2 and reject checkout and writes through its stale handle.
                  mainV2.branches().delete("branch2");
                  assertEquals(1, mainV2.branches().list().size());
                  RuntimeException deletedBranch =
                      assertThrows(
                          RuntimeException.class, () -> mainV2.checkout(Ref.ofBranch("branch2")));
                  assertTrue(
                      deletedBranch
                          .getMessage()
                          .contains("Ref not found error: branch branch2 does not exist"),
                      deletedBranch.getMessage());
                  RuntimeException staleCommit =
                      assertThrows(
                          RuntimeException.class,
                          () ->
                              branch2V4
                                  .newTransactionBuilder()
                                  .operation(appendC)
                                  .build()
                                  .commit());
                  assertTrue(
                      staleCommit
                          .getMessage()
                          .contains("Ref not found error: branch branch2 does not exist"),
                      staleCommit.getMessage());
                  assertEquals(4, branch2V4.version());
                  assertEquals(1, mainV2.branches().list().size());

                  // Step 6. use checkout_branch to checkout branch1
                  try (Dataset branch2V4New = mainV2.checkout(Ref.ofBranch("branch1"))) {
                    assertEquals(3, branch2V4New.version());
                    assertEquals(8, branch2V4New.countRows()); // A(5) + B(3)
                  }

                  // Step 7. use checkout reference to checkout branch2
                  try (Dataset branch2V4New = mainV2.checkout(Ref.ofBranch("branch1", 2))) {
                    assertEquals(2, branch2V4New.version());
                    assertEquals(5, branch2V4New.countRows()); // A(5)
                  }

                  // Step 8. open the dataset directly at a reference
                  mainV2.tags().create("main_tag", Ref.ofMain(2));
                  try (Dataset opened = openAt(allocator, datasetPath, Ref.ofBranch("branch1"))) {
                    assertEquals(3, opened.version());
                    assertEquals(8, opened.countRows()); // A(5) + B(3)
                    assertTrue(opened.uri().contains("tree/branch1"), opened.uri());
                  }
                  try (Dataset opened =
                      openAt(allocator, datasetPath, Ref.ofBranch("branch1", 2))) {
                    assertEquals(2, opened.version());
                    assertEquals(5, opened.countRows()); // A(5)
                    assertTrue(opened.uri().contains("tree/branch1"), opened.uri());
                  }
                  // main has no version 3, only branch1 does.
                  try (Dataset opened =
                      openAt(allocator, datasetPath, Ref.ofBranch("branch1", 3))) {
                    assertEquals(3, opened.version());
                    assertEquals(8, opened.countRows()); // A(5) + B(3)
                    assertTrue(opened.uri().contains("tree/branch1"), opened.uri());
                  }
                  try (Dataset opened = openAt(allocator, datasetPath, Ref.ofMain(1))) {
                    assertEquals(1, opened.version());
                    assertEquals(0, opened.countRows());
                    assertFalse(opened.uri().contains("tree/"), opened.uri());
                  }
                  try (Dataset opened = openAt(allocator, datasetPath, Ref.ofMain())) {
                    assertEquals(2, opened.version());
                    assertEquals(5, opened.countRows()); // A(5)
                    assertFalse(opened.uri().contains("tree/"), opened.uri());
                  }
                  try (Dataset opened = openAt(allocator, datasetPath, Ref.ofBranch("main", 1))) {
                    assertEquals(1, opened.version());
                    assertFalse(opened.uri().contains("tree/"), opened.uri());
                  }
                  try (Dataset opened = openAt(allocator, datasetPath, Ref.ofTag("main_tag"))) {
                    assertEquals(2, opened.version());
                    assertEquals(5, opened.countRows()); // A(5)
                    assertFalse(opened.uri().contains("tree/"), opened.uri());
                  }
                  // "tag" points at branch1:3, so it opens branch1, not version 3 of main.
                  try (Dataset opened = openAt(allocator, datasetPath, Ref.ofTag("tag"))) {
                    assertEquals(3, opened.version());
                    assertEquals(8, opened.countRows()); // A(5) + B(3)
                    assertTrue(opened.uri().contains("tree/branch1"), opened.uri());
                  }
                  RuntimeException missingBranch =
                      assertThrows(
                          RuntimeException.class,
                          () -> openAt(allocator, datasetPath, Ref.ofBranch("no_such_branch")));
                  assertTrue(
                      missingBranch
                          .getMessage()
                          .contains("Ref not found error: branch no_such_branch does not exist"),
                      missingBranch.getMessage());
                  RuntimeException missingTag =
                      assertThrows(
                          RuntimeException.class,
                          () -> openAt(allocator, datasetPath, Ref.ofTag("no_such_tag")));
                  assertTrue(
                      missingTag.getMessage().contains("no_such_tag"), missingTag.getMessage());
                  IllegalArgumentException missingVersion =
                      assertThrows(
                          IllegalArgumentException.class,
                          () -> openAt(allocator, datasetPath, Ref.ofBranch("branch1", 99)));
                  assertTrue(
                      missingVersion.getMessage().contains("branch1"), missingVersion.getMessage());
                }
              }
            }
          }
        }
      }
    }
  }

  private static Dataset openAt(BufferAllocator allocator, String path, Ref ref) {
    return Dataset.open(allocator, path, new ReadOptions.Builder().setRef(ref).build());
  }

  @Test
  void testReadOptionsRejectsConflictingRef() {
    ReadOptions.Builder withVersion =
        new ReadOptions.Builder().setVersion(1).setRef(Ref.ofBranch("branch1"));
    IllegalArgumentException e = assertThrows(IllegalArgumentException.class, withVersion::build);
    assertTrue(e.getMessage().contains("both version (1) and ref"), e.getMessage());

    ReadOptions.Builder withManifest =
        new ReadOptions.Builder()
            .setSerializedManifest(ByteBuffer.allocateDirect(1))
            .setRef(Ref.ofBranch("branch1"));
    e = assertThrows(IllegalArgumentException.class, withManifest::build);
    assertTrue(e.getMessage().contains("serialized manifest and ref"), e.getMessage());
  }

  @Test
  void testOptimizingIndices(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("optimize_scalar").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      // version 1, empty dataset
      try (Dataset ignored = testDataset.createEmptyDataset()) {
        // write first fragment at version 1 -> dataset version 2
        try (Dataset dsWithData = testDataset.write(1, 10)) {
          ScalarIndexParams scalarParams =
              ScalarIndexParams.create("btree", "{\"zone_size\": 2048}");
          IndexParams indexParams =
              IndexParams.builder().setScalarIndexParams(scalarParams).build();

          dsWithData.createIndex(
              Collections.singletonList("id"),
              IndexType.BTREE,
              Optional.of("id_idx"),
              indexParams,
              true);

          List<Index> beforeIndexes = dsWithData.getIndexes();
          Index idIndexBefore =
              beforeIndexes.stream()
                  .filter(idx -> "id_idx".equals(idx.name()))
                  .findFirst()
                  .orElse(null);
          assertNotNull(idIndexBefore);
          List<Integer> beforeFragments = idIndexBefore.fragments().orElse(Collections.emptyList());
          assertTrue(beforeFragments.contains(0));
          assertEquals(1, beforeFragments.size());
        }

        // append new fragment using readVersion 2 -> dataset version 3
        try (Dataset dsAppended = testDataset.write(2, 10)) {
          OptimizeOptions options = OptimizeOptions.builder().numIndicesToMerge(0).build();
          dsAppended.optimizeIndices(options);

          List<Index> idIndexes =
              dsAppended.getIndexes().stream()
                  .filter(idx -> "id_idx".equals(idx.name()))
                  .collect(Collectors.toList());
          assertEquals(
              2,
              idIndexes.size(),
              "append-only optimize must add a delta segment instead of merging");

          Set<Integer> coveredFragments =
              idIndexes.stream()
                  .flatMap(idx -> idx.fragments().orElse(Collections.emptyList()).stream())
                  .collect(Collectors.toSet());
          assertEquals(new HashSet<>(Arrays.asList(0, 1)), coveredFragments);
        }
      }
    }
  }

  // ===== Blob API tests =====
  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testTakeBlobsSelectorsAcrossCompaction(boolean buffered, @TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("blob_selectors").toString();
    try (RootAllocator allocator = new RootAllocator();
        Dataset original = createBlobV2SelectorDataset(allocator, path);
        Dataset current = Dataset.open().allocator(allocator).uri(path).build()) {
      assertTrue(original.hasStableRowIds());
      assertEquals(2, original.getFragments().size());
      List<Long> originalAddresses = assertBlobSelectors(original, false, buffered);
      assertNotEquals(3L, originalAddresses.get(0).longValue());

      IllegalArgumentException missingId =
          assertThrows(
              IllegalArgumentException.class,
              () -> current.takeBlobs(Arrays.asList(3L, 6L, 1L), "blobs"));
      assertTrue(missingId.getMessage().contains("first missing: [6]"));
      IllegalArgumentException addressAsId =
          assertThrows(
              IllegalArgumentException.class, () -> current.takeBlobs(originalAddresses, "blobs"));
      assertTrue(addressAsId.getMessage().contains("first missing: [" + originalAddresses.get(0)));
      IllegalArgumentException missingIndex =
          assertThrows(
              IllegalArgumentException.class,
              () -> current.takeBlobsByIndices(Collections.singletonList(6L), "blobs"));
      assertTrue(missingIndex.getMessage().contains("non-existent fragment"));
      IllegalArgumentException missingAddress =
          assertThrows(
              IllegalArgumentException.class,
              () -> current.takeBlobsByAddresses(Collections.singletonList(-1L), "blobs"));
      assertTrue(missingAddress.getMessage().contains("non-existent fragment: 4294967295"));

      current.delete("id = 0");
      IllegalArgumentException deletedId =
          assertThrows(
              IllegalArgumentException.class,
              () -> current.takeBlobs(Arrays.asList(3L, 0L, 1L), "blobs"));
      assertTrue(deletedId.getMessage().contains("first missing: [0]"));
      UnsupportedOperationException deletedAddress =
          assertThrows(
              UnsupportedOperationException.class,
              () -> current.takeBlobsByAddresses(Collections.singletonList(0L), "blobs"));
      assertTrue(deletedAddress.getMessage().contains("must not target deleted rows"));
      assertBlobSelectors(current, true, buffered);

      current.compact(CompactionOptions.builder().withTargetRowsPerFragment(6L).build());
      assertTrue(current.version() > original.version());
      assertEquals(1, current.getFragments().size());
      List<Long> compactedAddresses = assertBlobSelectors(current, true, buffered);
      assertNotEquals(originalAddresses, compactedAddresses);
      IllegalArgumentException staleAddress =
          assertThrows(
              IllegalArgumentException.class,
              () ->
                  current.takeBlobsByAddresses(
                      Collections.singletonList(originalAddresses.get(0)), "blobs"));
      assertTrue(staleAddress.getMessage().contains("non-existent fragment"));

      for (List<Long> addresses :
          List.of(
              List.of(0L, 1L << 32),
              List.of(1L << 32, 0L),
              originalAddresses,
              List.of(compactedAddresses.get(0), 0L))) {
        IllegalArgumentException staleAddresses =
            assertThrows(
                IllegalArgumentException.class,
                () -> {
                  if (buffered) {
                    current.takeBlobsByAddresses(addresses, "blobs", 16L);
                  } else {
                    current.takeBlobsByAddresses(addresses, "blobs");
                  }
                });
        assertTrue(staleAddresses.getMessage().contains("fragment"));
      }

      assertEquals(originalAddresses, assertBlobSelectors(original, false, buffered));
      try (Dataset reopened = current.checkoutVersion(original.version())) {
        assertEquals(originalAddresses, assertBlobSelectors(reopened, false, buffered));
        try (BlobFile blob = reopened.takeBlobsByAddresses(List.of(0L), "blobs").get(0)) {
          assertArrayEquals(new byte[] {0, 10}, blob.read());
        }
      }
    }
  }

  private static Dataset createBlobV2SelectorDataset(BufferAllocator allocator, String path) {
    Field blobField =
        new Field(
            "blobs",
            new FieldType(
                true,
                ArrowType.Struct.INSTANCE,
                null,
                Collections.singletonMap("ARROW:extension:name", "lance.blob.v2")),
            Arrays.asList(
                Field.nullable("data", ArrowType.LargeBinary.INSTANCE),
                Field.nullable("uri", ArrowType.Utf8.INSTANCE)));
    Schema schema =
        new Schema(Arrays.asList(Field.notNullable("id", new ArrowType.Int(32, true)), blobField));
    try (Dataset empty =
            Dataset.write()
                .allocator(allocator)
                .uri(path)
                .schema(schema)
                .enableStableRowIds(true)
                .dataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_2_2)
                .execute();
        VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      IntVector ids = (IntVector) root.getVector("id");
      StructVector blobs = (StructVector) root.getVector("blobs");
      LargeVarBinaryVector data = (LargeVarBinaryVector) blobs.getChild("data");
      for (int i = 0; i < 6; i++) {
        ids.setSafe(i, i);
        if (i % 3 == 1) {
          blobs.setNull(i);
        } else {
          blobs.setIndexDefined(i);
          data.setSafe(i, i % 3 == 2 ? new byte[0] : new byte[] {(byte) i, 10});
        }
      }
      root.setRowCount(6);
      List<FragmentMetadata> fragments =
          Fragment.create(
              path,
              allocator,
              root,
              new WriteParams.Builder()
                  .withMode(WriteParams.WriteMode.APPEND)
                  .withEnableStableRowIds(true)
                  .withDataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_2_2)
                  .withMaxRowsPerFile(3)
                  .build());
      try (Transaction transaction =
          new Transaction.Builder()
              .readVersion(empty.version())
              .operation(Append.builder().fragments(fragments).build())
              .build()) {
        return new CommitBuilder(empty).execute(transaction);
      }
    }
  }

  private static List<Long> assertBlobSelectors(Dataset dataset, boolean deleted, boolean buffered)
      throws Exception {
    Map<Long, Long> addressesById = new HashMap<>();
    try (LanceScanner scanner =
            dataset.newScan(
                new ScanOptions.Builder()
                    .columns(List.of("id"))
                    .withRowId(true)
                    .withRowAddress(true)
                    .build());
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        IntVector ids = (IntVector) root.getVector("id");
        UInt8Vector rowIds = (UInt8Vector) root.getVector("_rowid");
        UInt8Vector rowAddresses = (UInt8Vector) root.getVector("_rowaddr");
        for (int i = 0; i < root.getRowCount(); i++) {
          assertEquals(ids.get(i), rowIds.get(i));
          addressesById.put(rowIds.get(i), rowAddresses.get(i));
        }
      }
    }
    List<Long> rowIds = Arrays.asList(3L, 1L, 5L, 3L, 4L, 2L, 1L, 5L);
    List<Long> rowAddresses = rowIds.stream().map(addressesById::get).collect(Collectors.toList());
    List<Long> rowIndices =
        rowIds.stream().map(id -> deleted ? id - 1 : id).collect(Collectors.toList());
    assertBlobSelection(dataset.takeBlobs(rowIds, "blobs"));
    assertBlobSelection(dataset.takeBlobsByIndices(rowIndices, "blobs"));
    assertBlobSelection(
        buffered
            ? dataset.takeBlobsByAddresses(rowAddresses, "blobs", 16L)
            : dataset.takeBlobsByAddresses(rowAddresses, "blobs"));
    return rowAddresses;
  }

  private static void assertBlobSelection(List<BlobFile> blobs) throws IOException {
    byte[][] expected = {
      new byte[] {3, 10},
      null,
      new byte[0],
      new byte[] {3, 10},
      null,
      new byte[0],
      null,
      new byte[0]
    };
    try {
      assertEquals(expected.length, blobs.size());
      for (int i = 0; i < expected.length; i++) {
        if (expected[i] == null) {
          assertNull(blobs.get(i));
        } else {
          assertNotNull(blobs.get(i));
          assertEquals(expected[i].length, blobs.get(i).size());
          assertArrayEquals(expected[i], blobs.get(i).read());
        }
      }
    } finally {
      for (BlobFile blob : blobs) {
        if (blob != null) {
          blob.close();
        }
      }
    }
  }

  private static Dataset createStructTakeDataset(BufferAllocator allocator, String path) {
    Field structField =
        new Field(
            "s",
            FieldType.nullable(new ArrowType.Struct()),
            Collections.singletonList(Field.nullable("x", new ArrowType.Int(32, true))));
    Schema schema =
        new Schema(
            Arrays.asList(Field.notNullable("id", new ArrowType.Int(32, true)), structField));
    try (Dataset empty =
            Dataset.write()
                .allocator(allocator)
                .uri(path)
                .schema(schema)
                .enableStableRowIds(true)
                .execute();
        VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      IntVector ids = (IntVector) root.getVector("id");
      StructVector struct = (StructVector) root.getVector("s");
      IntVector x = (IntVector) struct.getChild("x");
      for (int i = 0; i < 6; i++) {
        ids.setSafe(i, i);
        if (i == 2) {
          struct.setNull(i);
        } else {
          struct.setIndexDefined(i);
          x.setSafe(i, i * 10);
        }
      }
      root.setRowCount(6);
      List<FragmentMetadata> fragments =
          Fragment.create(
              path,
              allocator,
              root,
              new WriteParams.Builder()
                  .withMode(WriteParams.WriteMode.APPEND)
                  .withEnableStableRowIds(true)
                  .withMaxRowsPerFile(3)
                  .build());
      try (Transaction transaction =
          new Transaction.Builder()
              .readVersion(empty.version())
              .operation(Append.builder().fragments(fragments).build())
              .build()) {
        return new CommitBuilder(empty).execute(transaction);
      }
    }
  }

  private static List<Long> listRowIds(Dataset dataset) throws Exception {
    List<Long> rowIds = new ArrayList<>();
    Set<Long> fragmentIds = new HashSet<>();
    try (LanceScanner scanner =
            dataset.newScan(
                new ScanOptions.Builder()
                    .columns(List.of("id"))
                    .withRowId(true)
                    .withRowAddress(true)
                    .build());
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        UInt8Vector ids = (UInt8Vector) root.getVector("_rowid");
        UInt8Vector addresses = (UInt8Vector) root.getVector("_rowaddr");
        for (int i = 0; i < root.getRowCount(); i++) {
          rowIds.add(ids.get(i));
          fragmentIds.add(addresses.get(i) >>> 32);
        }
      }
    }
    assertEquals(2, fragmentIds.size(), "expected row addresses in both fragments");
    return rowIds;
  }

  private static Stream<Arguments> missingStructProjections() {
    List<String> paths = Arrays.asList("missing", "s.missing", "id.child", "_rowid.child");
    return Stream.of("take", "takeRows")
        .flatMap(api -> paths.stream().map(path -> Arguments.of(api, path)));
  }

  private static void assertStructTakeResult(
      ArrowReader reader, long[] expectedIds, Integer[] expectedX) throws IOException {
    assertTrue(reader.loadNextBatch());
    VectorSchemaRoot root = reader.getVectorSchemaRoot();
    assertEquals(expectedIds.length, root.getRowCount());
    IntVector ids = (IntVector) root.getVector("id");
    StructVector struct = (StructVector) root.getVector("s");
    IntVector x = (IntVector) struct.getChild("x");
    for (int i = 0; i < expectedIds.length; i++) {
      assertEquals(expectedIds[i], ids.get(i));
      assertEquals(expectedX[i], x.getObject(i));
    }
    assertFalse(reader.loadNextBatch());
  }

  @Test
  void testTakeBlobsByAddressesValidatesInputs(@TempDir Path tempDir) throws Exception {
    try (RootAllocator allocator = new RootAllocator();
        Dataset dataset =
            createBlobV2SelectorDataset(allocator, tempDir.resolve("blobs").toString())) {
      IllegalArgumentException nullList =
          assertThrows(
              IllegalArgumentException.class, () -> dataset.takeBlobsByAddresses(null, "blobs"));
      assertTrue(nullList.getMessage().contains("rowAddresses cannot be null or empty"));
      IllegalArgumentException emptyList =
          assertThrows(
              IllegalArgumentException.class,
              () -> dataset.takeBlobsByAddresses(Collections.emptyList(), "blobs"));
      assertTrue(emptyList.getMessage().contains("rowAddresses cannot be null or empty"));
      IllegalArgumentException nullAddress =
          assertThrows(
              IllegalArgumentException.class,
              () -> dataset.takeBlobsByAddresses(Arrays.asList(0L, null), "blobs"));
      assertTrue(nullAddress.getMessage().contains("rowAddresses[1] cannot be null"));
      for (String column : Arrays.asList(null, "")) {
        IllegalArgumentException invalidColumn =
            assertThrows(
                IllegalArgumentException.class,
                () -> dataset.takeBlobsByAddresses(List.of(0L), column));
        assertTrue(invalidColumn.getMessage().contains("column cannot be null or empty"));
      }
      IllegalArgumentException negativeBuffer =
          assertThrows(
              IllegalArgumentException.class,
              () -> dataset.takeBlobsByAddresses(Collections.emptyList(), "blobs", -1L));
      assertTrue(negativeBuffer.getMessage().contains("bufferSize must be non-negative"));
      try (BlobFile blob = dataset.takeBlobsByAddresses(List.of(0L), "blobs", 0L).get(0)) {
        assertArrayEquals(new byte[] {0, 10}, blob.read());
      }
      dataset.close();
      IllegalArgumentException closed =
          assertThrows(
              IllegalArgumentException.class,
              () -> dataset.takeBlobsByAddresses(List.of(0L), "blobs"));
      assertTrue(closed.getMessage().contains("Dataset is closed"));
    }
  }

  @Test
  void testReadZeroLengthBlob(@TempDir Path tempDir) throws Exception {
    String base = tempDir.resolve("testReadZeroLengthBlob").toString();
    try (Dataset ds = TestUtils.createBlobDataset(base, 128, 8)) {
      List<BlobFile> blobs = ds.takeBlobsByIndices(Collections.singletonList(0L), "blobs");
      assertEquals(1, blobs.size());
      BlobFile blobFile = blobs.get(0);
      assertEquals(0L, blobFile.size());
      assertArrayEquals(new byte[0], blobFile.read());
      blobFile.close();
    }
  }

  @Test
  void testTakeNullBlobPreservesSelection(@TempDir Path tempDir) throws Exception {
    String base = tempDir.resolve("testTakeNullBlobPreservesSelection").toString();
    try (Dataset ds = TestUtils.createBlobDataset(base, 128, 8)) {
      List<BlobFile> blobs = ds.takeBlobsByIndices(Collections.singletonList(15L), "blobs");
      assertEquals(1, blobs.size());
      assertNull(blobs.get(0));
    }
  }

  @Test
  void testReadLargeBlobAndRanges(@TempDir Path tempDir) throws Exception {
    String base = tempDir.resolve("testReadLargeBlobAndRanges").toString();
    try (Dataset ds = TestUtils.createBlobDataset(base, 128, 8)) {
      List<BlobFile> blobs = ds.takeBlobsByIndices(Collections.singletonList(1L), "blobs");
      BlobFile blobFile = blobs.get(0);
      long size = blobFile.size();
      assertTrue(size >= 1_000_000, "expected large blob size");
      byte[] data1 = blobFile.readUpTo(256);
      assertEquals(256, data1.length);
      assertEquals(256L, blobFile.tell());
      blobFile.seek(512);
      byte[] range = blobFile.readUpTo(256);
      assertEquals(256, range.length);
      assertEquals(768L, blobFile.tell());
      blobFile.seek(0);
      byte[] all = blobFile.read();
      assertEquals(size, all.length);
      assertArrayEquals(Arrays.copyOfRange(all, 0, 256), data1);
      assertArrayEquals(Arrays.copyOfRange(all, 512, 768), range);
      blobFile.close();
    }
  }

  @Test
  void testReadSmallBlobSequentialIntegrity(@TempDir Path tempDir) throws Exception {
    String base = tempDir.resolve("testReadSmallBlobSequentialIntegrity").toString();
    try (Dataset ds = TestUtils.createBlobDataset(base, 64, 4)) {
      List<BlobFile> blobs = ds.takeBlobsByIndices(Collections.singletonList(2L), "blobs");
      BlobFile blobFile = blobs.get(0);
      long size = blobFile.size();
      assertTrue(size >= 128, "expected small blob size");

      blobFile.seek(0);
      byte[] data1 = blobFile.readUpTo(64);
      byte[] data2 = blobFile.readUpTo(64);
      byte[] restData = blobFile.read();
      byte[] combined = new byte[data1.length + data2.length + restData.length];
      System.arraycopy(data1, 0, combined, 0, data1.length);
      System.arraycopy(data2, 0, combined, data2.length, data2.length);
      System.arraycopy(restData, 0, combined, data1.length + data2.length, restData.length);

      blobFile.seek(0);
      byte[] allData = blobFile.read();
      assertArrayEquals(allData, combined);
      blobFile.close();
    }
  }

  @Test
  void testReadUpToFillsAcrossReadAheadBoundary(@TempDir Path tempDir) throws Exception {
    String base = tempDir.resolve("testReadUpToFillsAcrossReadAheadBoundary").toString();
    try (Dataset ds = TestUtils.createBlobDataset(base, 64, 4)) {
      List<BlobFile> blobs = ds.takeBlobsByIndices(Collections.singletonList(2L), "blobs", 16L);
      BlobFile blobFile = blobs.get(0);
      byte[] first = blobFile.readUpTo(4);
      assertEquals(4, first.length);
      byte[] second = blobFile.readUpTo(20);
      assertEquals(20, second.length);
      assertEquals(24L, blobFile.tell());
      blobFile.seek(0);
      byte[] all = blobFile.read();
      assertArrayEquals(Arrays.copyOfRange(all, 0, 4), first);
      assertArrayEquals(Arrays.copyOfRange(all, 4, 24), second);
      blobFile.close();
    }
  }

  @Test
  void testSetReadBufferSizeZeroStillReadsPayload(@TempDir Path tempDir) throws Exception {
    String base = tempDir.resolve("testSetReadBufferSizeZeroStillReadsPayload").toString();
    try (Dataset ds = TestUtils.createBlobDataset(base, 64, 4)) {
      List<BlobFile> blobs = ds.takeBlobsByIndices(Collections.singletonList(2L), "blobs", 0L);
      BlobFile blobFile = blobs.get(0);
      byte[] first = blobFile.readUpTo(64);
      byte[] rest = blobFile.read();
      blobFile.seek(0);
      byte[] all = blobFile.read();
      byte[] combined = new byte[first.length + rest.length];
      System.arraycopy(first, 0, combined, 0, first.length);
      System.arraycopy(rest, 0, combined, first.length, rest.length);
      assertArrayEquals(all, combined);
      blobFile.close();
    }
  }

  @Test
  void testTakeBlobsRejectsNegativeBufferSizeForEmptySelection(@TempDir Path tempDir)
      throws Exception {
    String base =
        tempDir.resolve("testTakeBlobsRejectsNegativeBufferSizeForEmptySelection").toString();
    try (Dataset ds = TestUtils.createBlobDataset(base, 64, 4)) {
      assertThrows(
          IllegalArgumentException.class,
          () -> ds.takeBlobsByIndices(Collections.emptyList(), "blobs", -1L));
      assertThrows(
          IllegalArgumentException.class,
          () -> ds.takeBlobs(Collections.emptyList(), "blobs", -1L));
    }
  }

  @Test
  void testSetReadBufferSizeFailureClosesOpenedHandles(@TempDir Path tempDir) throws Exception {
    String base = tempDir.resolve("testSetReadBufferSizeFailureClosesOpenedHandles").toString();
    try (Dataset ds = TestUtils.createBlobDataset(base, 64, 4)) {
      List<BlobFile> blobs = ds.takeBlobsByIndices(Arrays.asList(0L, 1L), "blobs");
      blobs.get(1).close();
      assertThrows(RuntimeException.class, () -> Dataset.setBlobReadBufferSize(blobs, 1024L));
      assertThrows(RuntimeException.class, () -> blobs.get(0).readUpTo(1));
    }
  }

  @Test
  void testBlobFileCloseAndConcurrentUse(@TempDir Path tempDir) throws Exception {
    try (Dataset ds = TestUtils.createBlobDataset(tempDir.resolve("blob").toString(), 64, 4)) {
      BlobFile blob = ds.takeBlobsByIndices(List.of(2L), "blobs").get(0);
      byte[] expected = blob.readRange(0, 16);
      blob.close();
      blob.close();
      assertThrows(IllegalStateException.class, blob::read);
      assertThrows(IllegalStateException.class, () -> blob.readUpTo(1));
      assertThrows(IllegalStateException.class, () -> blob.readRange(0, 1));
      assertThrows(IllegalStateException.class, () -> blob.seek(0));
      assertThrows(IllegalStateException.class, () -> blob.setReadBufferSize(16));
      assertThrows(IllegalStateException.class, blob::tell);
      assertEquals(
          "BlobFile is closed", assertThrows(IllegalStateException.class, blob::size).getMessage());
      raceClose(
          () -> ds.takeBlobsByIndices(List.of(2L), "blobs").get(0),
          b -> {
            b.size();
            assertArrayEquals(expected, b.readRange(0, 16));
          },
          IllegalStateException.class,
          "BlobFile is closed");
    }
  }

  interface CheckedConsumer<T> {
    void accept(T value) throws Throwable;
  }

  static <T extends AutoCloseable> void raceClose(
      Callable<T> open, CheckedConsumer<T> use, Class<? extends Throwable> err, String msg)
      throws Exception {
    ExecutorService pool = Executors.newFixedThreadPool(6);
    try {
      for (int round = 0; round < 40; round++) {
        T res = open.call();
        CountDownLatch start = new CountDownLatch(1);
        List<Future<?>> futures = new ArrayList<>(6);
        for (int i = 0; i < 6; i++) {
          boolean closer = i >= 4;
          futures.add(
              pool.submit(
                  () -> {
                    start.await();
                    if (closer) {
                      res.close();
                      return null;
                    }
                    try {
                      for (int n = 0; n < 200; n++) use.accept(res);
                    } catch (Throwable t) {
                      assertEquals(msg, assertInstanceOf(err, t).getMessage());
                    }
                    return null;
                  }));
        }
        start.countDown();
        for (Future<?> f : futures) f.get(30, TimeUnit.SECONDS);
      }
    } finally {
      pool.shutdownNow();
    }
  }

  @Test
  public void testIndexStatistics(@TempDir Path tempDir) throws Exception {
    Path datasetPath = tempDir.resolve("testIndexStatistics");

    try (TestVectorDataset vectorDataset = new TestVectorDataset(datasetPath)) {
      try (Dataset dataset = vectorDataset.create()) {
        ScalarIndexParams scalarParams = ScalarIndexParams.create("btree");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(scalarParams).build();
        dataset.createIndex(
            Collections.singletonList("i"),
            IndexType.BTREE,
            Optional.of(TestVectorDataset.indexName),
            indexParams,
            true);

        Map<String, Object> stats = dataset.getIndexStatistics(TestVectorDataset.indexName);
        assertNotNull(stats, "Index statistics JSON should not be null");
        assertFalse(stats.isEmpty(), "Index statistics JSON should not be empty");

        assertEquals(
            TestVectorDataset.indexName,
            stats.get("name"),
            "Index statistics should contain the index name");
        assertEquals(
            "BTree",
            stats.get("index_type"),
            "Index statistics should contain index_type information");

        Index physicalSegment =
            dataset.getIndexes().stream()
                .filter(index -> TestVectorDataset.indexName.equals(index.name()))
                .findFirst()
                .orElseThrow();
        IndexSegmentStatistics segmentStatistics =
            dataset
                .getIndexSegmentStatistics(
                    TestVectorDataset.indexName, Collections.singletonList(physicalSegment.uuid()))
                .get(0);
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (ObjectOutputStream output = new ObjectOutputStream(bytes)) {
          output.writeObject(segmentStatistics);
        }
        IndexSegmentStatistics restored;
        try (ObjectInputStream input =
            new ObjectInputStream(new ByteArrayInputStream(bytes.toByteArray()))) {
          restored = (IndexSegmentStatistics) input.readObject();
        }
        assertEquals(segmentStatistics.getIndexUuid(), restored.getIndexUuid());
        assertEquals(
            stats,
            dataset.getIndexStatisticsFromSegments(
                TestVectorDataset.indexName, Collections.singletonList(restored)));
        assertThrows(
            IllegalArgumentException.class,
            () ->
                dataset.getIndexStatisticsFromSegments(
                    TestVectorDataset.indexName, Arrays.asList(restored, restored)));
        dataset.delete("i = 0");
        assertThrows(
            IllegalArgumentException.class,
            () ->
                dataset.getIndexStatisticsFromSegments(
                    TestVectorDataset.indexName, Collections.singletonList(restored)));
        assertThrows(
            IllegalArgumentException.class,
            () ->
                dataset.getIndexSegmentStatistics(
                    "", Collections.singletonList(physicalSegment.uuid())));
        assertThrows(
            IllegalArgumentException.class,
            () -> dataset.getIndexSegmentStatistics(TestVectorDataset.indexName, null));
        assertThrows(
            IllegalArgumentException.class,
            () -> dataset.getIndexStatisticsFromSegments(TestVectorDataset.indexName, null));
      }
    }
  }

  @Test
  void testIndexScanStatistics(@TempDir Path tempDir) throws Exception {
    try (RootAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset data =
          new TestUtils.SimpleTestDataset(allocator, tempDir.toString());
      data.createEmptyDataset().close();
      try (Dataset indexed = data.write(1, 5)) {
        indexed.createIndex(
            IndexOptions.builder(
                    List.of("name"),
                    IndexType.INVERTED,
                    IndexParams.builder()
                        .setScalarIndexParams(
                            InvertedIndexParams.builder()
                                .baseTokenizer("whitespace")
                                .withPosition(true)
                                .build())
                        .build())
                .withIndexName("text_idx")
                .build());
        indexed.createIndex(
            List.of("id"),
            IndexType.BTREE,
            Optional.of("id_idx"),
            IndexParams.builder().setScalarIndexParams(BTreeIndexParams.builder().build()).build(),
            true);
        long version = indexed.version();

        try (Dataset appended = data.write(version, 3)) {
          IndexScanStatistics initial = indexed.getIndexScanStatistics("text_idx");
          assertEquals(version, initial.getDatasetVersion());
          assertEquals(
              0L, initial.getCoverage().orElseThrow().getUncoveredFragmentLiveRows().orElseThrow());
          assertTrue(initial.getSegments().get(0).getFts().isEmpty());
          Map<String, Object> details = JsonUtils.fromJson(initial.getDetailsJson().orElseThrow());
          assertEquals("whitespace", details.get("base_tokenizer"));
          assertEquals(Boolean.TRUE, details.get("with_position"));

          List<String> names = List.of("text_idx", "id_idx", "text_idx");
          List<IndexScanStatistics> results =
              appended.getIndexScanStatisticsMany(
                  names, IndexScanStatisticsOptions.builder().includeFtsStats(true).build());
          assertEquals(
              names,
              results.stream().map(IndexScanStatistics::getIndexName).collect(Collectors.toList()));
          assertEquals(appended.version(), results.get(0).getDatasetVersion());
          IndexScanCoverage coverage = results.get(0).getCoverage().orElseThrow();
          assertEquals(1L, coverage.getCoveredFragmentCount());
          assertEquals(3L, coverage.getUncoveredFragmentLiveRows().orElseThrow());
          assertEquals(0L, coverage.getOverlayStaleRowSlots());
          assertTrue(results.get(1).getSegments().get(0).getFts().isEmpty());
          IndexScanFtsStatistics fts = results.get(2).getSegments().get(0).getFts().orElseThrow();
          assertEquals(DocumentGranularity.ROW, fts.getDocumentGranularity().orElseThrow());
          assertEquals(5L, fts.getNumDocuments().orElseThrow());
          assertEquals(6L, fts.getVocabSize().orElseThrow());
          assertEquals(10L, fts.getTotalPostings().orElseThrow());
          assertEquals(2.0, fts.getAvgDocumentLength().orElseThrow());

          IndexScanStatistics verified =
              appended.getIndexScanStatistics(
                  "text_idx",
                  IndexScanStatisticsOptions.builder().includeSegmentStats(true).build());
          assertTrue(verified.getSegments().get(0).getFts().isEmpty());
          assertEquals(appended.version(), indexed.latestVersion());

          // The overlay changes id in two rows but name in only one, all in the indexed fragment.
          try (Dataset updated =
              FragmentOverlayRoundTripTest.overlaySparse(
                  allocator, appended, appended.getFragments().get(0))) {
            List<IndexScanStatistics> stats =
                updated.getIndexScanStatisticsMany(List.of("text_idx", "id_idx"));
            IndexScanCoverage text = stats.get(0).getCoverage().orElseThrow();
            assertEquals(3L, text.getUncoveredFragmentLiveRows().orElseThrow());
            assertEquals(1L, text.getOverlayStaleRowSlots());
            assertEquals(2L, stats.get(1).getCoverage().orElseThrow().getOverlayStaleRowSlots());
          }
        }
      }
    }
  }

  @Test
  void testIndexScanStatisticsForListElements(@TempDir Path tempDir) throws Exception {
    try (RootAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset data =
          new TestUtils.SimpleTestDataset(allocator, tempDir.toString());
      data.createEmptyDataset().close();
      try (Dataset dataset = data.write(1, 1)) {
        dataset.addColumns(
            new SqlExpressions.Builder()
                .withExpression("items", "make_array(name, 'lance')")
                .build(),
            Optional.empty());
        dataset.createIndex(
            List.of("items"),
            IndexType.INVERTED,
            Optional.of("items_idx"),
            IndexParams.builder()
                .setScalarIndexParams(
                    InvertedIndexParams.builder()
                        .documentGranularity(DocumentGranularity.LIST_ELEMENT)
                        .build())
                .build(),
            true);

        IndexScanStatistics stats =
            dataset.getIndexScanStatistics(
                "items_idx", IndexScanStatisticsOptions.builder().includeFtsStats(true).build());
        IndexScanFtsStatistics fts = stats.getSegments().get(0).getFts().orElseThrow();
        assertEquals(DocumentGranularity.LIST_ELEMENT, fts.getDocumentGranularity().orElseThrow());
        assertEquals(2L, fts.getNumDocuments().orElseThrow());
      }
    }
  }

  @Test
  void testIndexScanStatisticsVerifyLegacyCoverage() {
    // The legacy segment bitmaps overlap. Manifest-only inspection must leave coverage unknown.
    Path path = Path.of("..", "test_data", "v0.21.0", "bad_index_fragment_bitmap");
    try (Dataset dataset =
        Dataset.open().uri(path.toAbsolutePath().normalize().toString()).build()) {
      long version = dataset.version();
      IndexScanStatistics stats = dataset.getIndexScanStatistics("vector_idx");
      assertEquals(version, stats.getDatasetVersion());
      assertEquals(2, stats.getSegments().size());
      assertTrue(stats.getCoverage().isEmpty());
      assertTrue(stats.getDetailsJson().isEmpty());

      IndexScanStatistics verified =
          dataset.getIndexScanStatistics(
              "vector_idx", IndexScanStatisticsOptions.builder().includeSegmentStats(true).build());
      IndexScanCoverage coverage = verified.getCoverage().orElseThrow();
      assertEquals(2L, coverage.getCoveredFragmentCount());
      assertEquals(0L, coverage.getUncoveredFragmentLiveRows().orElseThrow());
      assertTrue(dataset.getIndexScanStatistics("vector_idx").getCoverage().isEmpty());
      assertEquals(version, dataset.latestVersion());
    }
  }

  @Test
  void testIndexScanStatisticsErrors(@TempDir Path tempDir) throws Exception {
    try (RootAllocator allocator = new RootAllocator();
        Dataset dataset =
            new TestUtils.SimpleTestDataset(allocator, tempDir.toString()).createEmptyDataset()) {
      assertTrue(dataset.getIndexScanStatisticsMany(List.of()).isEmpty());
      RuntimeException missing =
          assertThrows(
              RuntimeException.class,
              () -> dataset.getIndexScanStatisticsMany(List.of("first_missing", "second_missing")));
      assertTrue(missing.getMessage().contains("first_missing"));
    }
  }

  @Test
  public void testIndexStatisticsForDetachedVersion(@TempDir Path tempDir) throws Exception {
    try (RootAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, tempDir.toString());
      testDataset.createEmptyDataset(true).close();
      try (Dataset dataset = testDataset.write(1, 5)) {
        dataset.createIndex(
            Collections.singletonList("id"),
            IndexType.BTREE,
            Optional.of("id_idx"),
            IndexParams.builder().setScalarIndexParams(ScalarIndexParams.create("btree")).build(),
            true);
        Append append =
            Append.builder()
                .fragments(Collections.singletonList(testDataset.createNewFragment(3)))
                .build();
        SourcedTransaction transaction = dataset.newTransactionBuilder().operation(append).build();
        try (Dataset detached = dataset.commitTransaction(transaction.transaction(), true, false)) {
          assertTrue(detached.version() < 0);
          IndexScanStatistics scan = detached.getIndexScanStatistics("id_idx");
          assertEquals(detached.version(), scan.getDatasetVersion());
          assertEquals(
              3L, scan.getCoverage().orElseThrow().getUncoveredFragmentLiveRows().orElseThrow());
          Map<String, Object> expected = detached.getIndexStatistics("id_idx");
          assertEquals(5L, ((Number) expected.get("num_indexed_rows")).longValue());
          assertEquals(3L, ((Number) expected.get("num_unindexed_rows")).longValue());
          List<IndexSegmentStatistics> statistics =
              detached.getIndexSegmentStatistics(
                  "id_idx", Collections.singletonList(detached.getIndexes().get(0).uuid()));
          assertEquals(1, statistics.size());
          assertEquals(detached.version(), statistics.get(0).getReadVersion());
          assertEquals(expected, detached.getIndexStatisticsFromSegments("id_idx", statistics));
          assertThrows(
              IllegalArgumentException.class,
              () -> dataset.getIndexStatisticsFromSegments("id_idx", statistics));
        }
      }
    }
  }

  @Test
  public void testDescribeIndicesAfterDeferredCompaction(@TempDir Path tempDir) {
    try (RootAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, tempDir.toString());
      testDataset.createEmptyDataset().close();
      testDataset.write(1, 4).close();
      try (Dataset dataset = testDataset.write(2, 4)) {
        assertEquals(2, dataset.getFragments().size());
        dataset.createIndex(
            Collections.singletonList("id"),
            IndexType.BTREE,
            Optional.of("id_idx"),
            IndexParams.builder().setScalarIndexParams(BTreeIndexParams.builder().build()).build(),
            false);
        String indexDetails = dataset.describeIndices().get(0).getDetailsJson();

        dataset.compact(
            CompactionOptions.builder()
                .withTargetRowsPerFragment(8)
                .withDeferIndexRemap(true)
                .build());
        assertEquals(1, dataset.getFragments().size());
        assertEquals(8, dataset.countRows());

        List<IndexDescription> descriptions = dataset.describeIndices();
        assertEquals(2, descriptions.size());
        IndexDescription systemIndex = descriptions.get(0);
        assertEquals("__lance_frag_reuse", systemIndex.getName());
        assertEquals("FragmentReuse", systemIndex.getIndexType());
        assertEquals("{}", systemIndex.getDetailsJson());
        assertEquals(1, systemIndex.getSegments().size());
        assertFalse(systemIndex.getFragmentCoverage().isPresent());
        IndexDescription userIndex = descriptions.get(1);
        assertEquals("id_idx", userIndex.getName());
        assertEquals(indexDetails, userIndex.getDetailsJson());
        assertEquals(1, userIndex.getSegments().size());

        List<IndexDescription> summaries = dataset.describeIndexSummaries();
        assertEquals(2, summaries.size());
        assertEquals(systemIndex.getName(), summaries.get(0).getName());
        assertEquals(systemIndex.getDetailsJson(), summaries.get(0).getDetailsJson());
        assertEquals(userIndex.getName(), summaries.get(1).getName());
        assertEquals(indexDetails, summaries.get(1).getDetailsJson());
        assertTrue(summaries.stream().allMatch(summary -> summary.getSegments().isEmpty()));
      }
    }
  }

  @Test
  public void testDescribeIndicesByName(@TempDir Path tempDir) throws Exception {
    Path datasetPath = tempDir.resolve("testDescribeIndicesByName");

    try (TestVectorDataset vectorDataset = new TestVectorDataset(datasetPath)) {
      try (Dataset dataset = vectorDataset.create()) {
        dataset.createIndex(
            Collections.singletonList("i"),
            IndexType.BTREE,
            Optional.of("index1"),
            IndexParams.builder().setScalarIndexParams(BTreeIndexParams.builder().build()).build(),
            true);

        dataset.createIndex(
            Collections.singletonList("s"),
            IndexType.NGRAM,
            Optional.of("index2"),
            IndexParams.builder().setScalarIndexParams(NGramIndexParams.builder().build()).build(),
            true);

        IndexCriteria criteria = new IndexCriteria.Builder().hasName("index1").build();

        List<IndexDescription> descriptions = dataset.describeIndices(criteria);
        assertEquals(1, descriptions.size(), "Expected exactly one matching index");

        IndexDescription desc = descriptions.get(0);
        assertEquals("index1", desc.getName());
        assertTrue(desc.getRowsIndexed() > 0, "rowsIndexed should be positive");
        assertNotNull(desc.getMetadata(), "Metadata list should not be null");
        assertFalse(desc.getMetadata().isEmpty(), "Metadata list should not be empty");
        assertEquals(
            desc.getMetadata(), desc.getSegments(), "segments alias should match metadata");
        assertNotNull(desc.getDetailsJson(), "Details JSON should not be null");

        assertEquals(1, desc.getSegments().size(), "Expected exactly one physical segment");
        assertEquals("index1", desc.getSegments().get(0).name());
        assertEquals(
            Collections.emptyList(),
            desc.getSegments().get(0).coveringFields(),
            "no covering columns are declared yet");
        assertTrue(
            desc.getSegments().get(0).getSizeBytes().orElse(0L) > 0,
            "segment size should be positive");
        assertEquals(
            desc.getSegments().get(0).getSizeBytes(),
            desc.getTotalSizeBytes(),
            "single-segment size should equal the logical index size");
        IndexFragmentCoverage coverage =
            desc.getFragmentCoverage().orElseThrow(AssertionError::new);
        assertTrue(coverage.getCurrentFragmentCount() > 0);
        assertEquals(coverage.getCurrentFragmentCount(), coverage.getCoveredFragmentCount());
        assertEquals(0, coverage.getMissingFragmentCount());
        assertEquals(0, coverage.getStaleFragmentCount());
        assertTrue(coverage.getFragmentBitmapSizeBytes() > 0);
        assertEquals(1.0, coverage.getCoverageRatio().orElseThrow(AssertionError::new));

        List<IndexDescription> summaries = dataset.describeIndexSummaries(criteria);
        assertEquals(1, summaries.size());
        IndexDescription summary = summaries.get(0);
        assertEquals(desc.getName(), summary.getName());
        assertEquals(desc.getRowsIndexed(), summary.getRowsIndexed());
        assertEquals(desc.getTotalSizeBytes(), summary.getTotalSizeBytes());
        assertTrue(summary.getSegments().isEmpty());
        IndexFragmentCoverage summaryCoverage =
            summary.getFragmentCoverage().orElseThrow(AssertionError::new);
        assertEquals(coverage.getCoveredFragmentCount(), summaryCoverage.getCoveredFragmentCount());
        assertEquals(coverage.getCurrentFragmentCount(), summaryCoverage.getCurrentFragmentCount());
        assertEquals(coverage.getMissingFragmentCount(), summaryCoverage.getMissingFragmentCount());
        assertEquals(coverage.getStaleFragmentCount(), summaryCoverage.getStaleFragmentCount());
        assertEquals(
            coverage.getFragmentBitmapSizeBytes(), summaryCoverage.getFragmentBitmapSizeBytes());
        assertTrue(
            new IndexFragmentCoverage(0, 0, 0, 0, 0).getCoverageRatio().isEmpty(),
            "an empty fragment set has no coverage ratio");

        descriptions = dataset.describeIndices();
        assertEquals(2, descriptions.size(), "Expected exactly one matching index");
        for (IndexDescription indexDesc : descriptions) {
          assertTrue(indexDesc.getRowsIndexed() > 0, "rowsIndexed should be positive");
          assertNotNull(indexDesc.getMetadata(), "Metadata list should not be null");
          assertFalse(indexDesc.getMetadata().isEmpty(), "Metadata list should not be empty");
          assertEquals(
              indexDesc.getMetadata(),
              indexDesc.getSegments(),
              "segments alias should match metadata");
          assertNotNull(indexDesc.getDetailsJson(), "Details JSON should not be null");
          assertTrue(
              indexDesc.getTotalSizeBytes().orElse(0L) > 0, "total index size should be positive");
        }
      }
    }
  }

  @Test
  void testDropIndex(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("drop_index").toString();

    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      // 1. write two fragments
      testDataset.write(1, 10).close();
      try (Dataset dataset = testDataset.write(2, 10)) {
        List<Fragment> fragments = dataset.getFragments();
        assertEquals(2, dataset.getFragments().size());

        ScalarIndexParams scalarParams = ScalarIndexParams.create("btree", "{\"zone_size\": 2048}");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(scalarParams).build();

        // 2. partially create index
        List<Index> segments = new ArrayList<>();
        for (Fragment fragment : fragments) {
          segments.add(
              dataset.createIndex(
                  IndexOptions.builder(
                          Collections.singletonList("name"), IndexType.BTREE, indexParams)
                      .withIndexName("test_index")
                      .withFragmentIds(Collections.singletonList(fragment.getId()))
                      .build()));
        }

        // then no index should have been created
        assertFalse(
            dataset.listIndexes().contains("test_index"),
            "Partially created index should not present");

        // 3. commit the index
        List<Index> committed = dataset.commitExistingIndexSegments("test_index", "name", segments);
        assertEquals(2, committed.size());
        assertTrue(dataset.listIndexes().contains("test_index"));

        List<Index> indexes = dataset.getIndexes();
        assertTrue(indexes.stream().anyMatch(idx -> idx.name().equals("test_index")));

        dataset.dropIndex("test_index");

        List<String> indexNamesAfterDrop = dataset.listIndexes();
        assertFalse(indexNamesAfterDrop.contains("test_index"));
      }
    }
  }

  @Test
  void testPrewarmIndex(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("prewarm_index").toString();

    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      testDataset.write(1, 10).close();
      UUID textSegment;
      List<UUID> idSegments = new ArrayList<>();
      try (Dataset dataset = testDataset.write(2, 10)) {
        IndexParams textParams =
            IndexParams.builder()
                .setScalarIndexParams(InvertedIndexParams.builder().withPosition(true).build())
                .build();
        textSegment =
            dataset
                .createIndex(
                    IndexOptions.builder(
                            Collections.singletonList("name"), IndexType.INVERTED, textParams)
                        .withIndexName("text_index")
                        .build())
                .uuid();

        ScalarIndexParams scalarParams = ScalarIndexParams.create("btree", "{\"zone_size\": 2048}");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(scalarParams).build();
        List<Index> segments = new ArrayList<>();
        for (Fragment fragment : dataset.getFragments()) {
          segments.add(
              dataset.createIndex(
                  IndexOptions.builder(
                          Collections.singletonList("id"), IndexType.BTREE, indexParams)
                      .withIndexName("id_index")
                      .withFragmentIds(Collections.singletonList(fragment.getId()))
                      .build()));
        }
        for (Index segment : dataset.commitExistingIndexSegments("id_index", "id", segments)) {
          idSegments.add(segment.uuid());
        }
      }
      assertEquals(2, idSegments.size());

      // Only a prewarm loads index cache entries with the warm origin, and each call below gets
      // its own empty session, so the counts show what that call loaded.
      long oneSegmentLoads =
          warmLoads(
              datasetPath,
              allocator,
              "id_index",
              PrewarmOptions.builder().indexSegments(idSegments.subList(0, 1)).build());
      assertTrue(oneSegmentLoads > 0, "prewarming one segment should load its pages");
      long allSegmentsLoads = warmLoads(datasetPath, allocator, "id_index", null);
      assertTrue(
          allSegmentsLoads > oneSegmentLoads,
          allSegmentsLoads + " loads for two segments, " + oneSegmentLoads + " for one");
      assertEquals(
          0,
          warmLoads(
              datasetPath,
              allocator,
              "id_index",
              PrewarmOptions.builder().indexSegments(Collections.emptyList()).build()));

      PrewarmOptions withPosition = PrewarmOptions.builder().withPosition(true).build();
      assertTrue(warmLoads(datasetPath, allocator, "text_index", withPosition) > 0);
      PrewarmOptions textSegmentWithPosition =
          PrewarmOptions.builder()
              .withPosition(true)
              .indexSegments(Collections.singletonList(textSegment))
              .build();
      assertTrue(warmLoads(datasetPath, allocator, "text_index", textSegmentWithPosition) > 0);

      Dataset dataset = Dataset.open().allocator(allocator).uri(datasetPath).build();
      try {
        RuntimeException missingIndex =
            assertThrows(RuntimeException.class, () -> dataset.prewarmIndex("missing"));
        assertTrue(missingIndex.getMessage().contains("name=missing"), missingIndex.getMessage());

        UUID unknown = UUID.randomUUID();
        RuntimeException missingSegment =
            assertThrows(
                RuntimeException.class,
                () ->
                    dataset.prewarmIndex(
                        "id_index",
                        PrewarmOptions.builder()
                            .indexSegments(Collections.singletonList(unknown))
                            .build()));
        assertTrue(
            missingSegment.getMessage().contains(unknown.toString()), missingSegment.getMessage());

        // Positions belong to inverted indices, with or without a segment list.
        PrewarmOptions idSegmentWithPosition =
            PrewarmOptions.builder()
                .withPosition(true)
                .indexSegments(idSegments.subList(0, 1))
                .build();
        for (PrewarmOptions options : Arrays.asList(withPosition, idSegmentWithPosition)) {
          IllegalArgumentException notInverted =
              assertThrows(
                  IllegalArgumentException.class, () -> dataset.prewarmIndex("id_index", options));
          assertTrue(
              notInverted.getMessage().contains("inverted indices"), notInverted.getMessage());
        }
      } finally {
        dataset.close();
      }
      IllegalArgumentException closed =
          assertThrows(IllegalArgumentException.class, () -> dataset.prewarmIndex("id_index"));
      assertTrue(closed.getMessage().contains("Dataset is closed"), closed.getMessage());
    }
  }

  /**
   * Prewarms an index through a new session and returns how many index cache entries the prewarm
   * loaded. A null {@code options} uses the overload without options.
   */
  private static long warmLoads(
      String datasetPath, BufferAllocator allocator, String indexName, PrewarmOptions options) {
    try (Session session = Session.builder().build();
        Dataset dataset =
            Dataset.open().allocator(allocator).uri(datasetPath).session(session).build()) {
      CacheDiagnostics.WarmActivity before =
          session.getCacheDiagnostics(true).getIndex().getActivity().getWarm();
      if (options == null) {
        dataset.prewarmIndex(indexName);
      } else {
        dataset.prewarmIndex(indexName, options);
      }
      CacheDiagnostics.WarmActivity after =
          session.getCacheDiagnostics(true).getIndex().getActivity().getWarm();
      long loads = after.getLoadsSucceeded() - before.getLoadsSucceeded();
      assertEquals(
          loads > 0,
          after.getLoadBytes() > before.getLoadBytes(),
          "warm load bytes should grow exactly when entries were loaded");
      return loads;
    }
  }

  @Test
  void testDropIndexNonExistent(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("drop_index_nonexistent").toString();

    Schema schema =
        new Schema(
            Arrays.asList(
                Field.nullable("id", new ArrowType.Int(32, true)),
                Field.nullable("name", new ArrowType.Utf8())),
            null);

    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      try (Dataset dataset =
          Dataset.create(allocator, datasetPath, schema, new WriteParams.Builder().build())) {
        assertEquals(1, dataset.version());

        assertThrows(RuntimeException.class, () -> dataset.dropIndex("nonexistent"));

        assertEquals(1, dataset.version());
        assertTrue(dataset.listIndexes().isEmpty());
        assertTrue(dataset.getIndexes().isEmpty());
      }
    }
  }

  /**
   * Creates a 2.3 dataset with {@code id} 1..8 and {@code d = id} as Decimal32(9, 2), in two
   * fragments of four rows.
   */
  private static void createDecimal32Dataset(String path, BufferAllocator allocator)
      throws Exception {
    Schema idSchema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));
    WriteParams params =
        new WriteParams.Builder()
            .withDataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_NEXT)
            .build();
    try (VectorSchemaRoot root = VectorSchemaRoot.create(idSchema, allocator)) {
      root.allocateNew();
      IntVector ids = (IntVector) root.getVector("id");
      for (int i = 0; i < 8; i++) {
        ids.setSafe(i, i + 1);
      }
      root.setRowCount(8);
      Dataset.create(allocator, path, idSchema, params).close();
      List<FragmentMetadata> fragments =
          Fragment.create(
              path,
              allocator,
              root,
              new WriteParams.Builder()
                  .withMode(WriteParams.WriteMode.APPEND)
                  .withDataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_NEXT)
                  .withMaxRowsPerFile(4)
                  .build());
      assertEquals(2, fragments.size());
      Dataset.commit(allocator, path, new FragmentOperation.Append(fragments), Optional.of(1L))
          .close();
    }
    try (Dataset dataset = Dataset.open(path, allocator)) {
      dataset.addColumns(
          new SqlExpressions.Builder()
              .withExpression("d", "arrow_cast(id, 'Decimal32(9, 2)')")
              .build(),
          Optional.empty());
    }
  }

  private static List<BigDecimal> readDecimals(ArrowReader reader) throws IOException {
    List<BigDecimal> values = new ArrayList<>();
    while (reader.loadNextBatch()) {
      VectorSchemaRoot root = reader.getVectorSchemaRoot();
      assertEquals(new ArrowType.Decimal(9, 2, 128), root.getSchema().findField("d").getType());
      DecimalVector d = (DecimalVector) root.getVector("d");
      for (int i = 0; i < d.getValueCount(); i++) {
        values.add(d.getObject(i));
      }
    }
    values.sort(null);
    return values;
  }

  private static List<BigDecimal> decimals(int... values) {
    List<BigDecimal> result = new ArrayList<>();
    for (int v : values) {
      result.add(new BigDecimal(v).setScale(2));
    }
    return result;
  }

  interface DatasetReader {
    List<BigDecimal> read(Dataset dataset, BufferAllocator allocator) throws Exception;
  }

  static Stream<Arguments> decimal32ReadPaths() {
    return Stream.of(
        Arguments.of(
            "scan",
            (DatasetReader)
                (dataset, allocator) -> {
                  try (LanceScanner scanner = dataset.newScan();
                      ArrowReader reader = scanner.scanBatches()) {
                    return readDecimals(reader);
                  }
                },
            decimals(1, 2, 3, 4, 5, 6, 7, 8)),
        Arguments.of(
            "asyncScan",
            (DatasetReader)
                (dataset, allocator) -> {
                  try (AsyncScanner scanner =
                      AsyncScanner.create(dataset, new ScanOptions.Builder().build(), allocator)) {
                    assertEquals(
                        new ArrowType.Decimal(9, 2, 128),
                        scanner.schema().findField("d").getType());
                    try (ArrowReader reader =
                        scanner.scanBatchesAsync().get(30, TimeUnit.SECONDS)) {
                      return readDecimals(reader);
                    }
                  }
                },
            decimals(1, 2, 3, 4, 5, 6, 7, 8)),
        Arguments.of(
            "take",
            (DatasetReader)
                (dataset, allocator) -> {
                  try (ArrowReader reader =
                      dataset.take(Arrays.asList(0L, 7L), Collections.singletonList("d"))) {
                    return readDecimals(reader);
                  }
                },
            decimals(1, 8)),
        Arguments.of(
            "takeRows",
            (DatasetReader)
                (dataset, allocator) -> {
                  // Row addresses: fragment 0 row 0 and fragment 1 row 3.
                  try (ArrowReader reader =
                      dataset.takeRows(
                          Arrays.asList(0L, (1L << 32) | 3L), Collections.singletonList("d"))) {
                    return readDecimals(reader);
                  }
                },
            decimals(1, 8)),
        Arguments.of(
            "sample",
            (DatasetReader)
                (dataset, allocator) -> {
                  try (ArrowReader reader = dataset.sample(8, Collections.singletonList("d"))) {
                    return readDecimals(reader);
                  }
                },
            decimals(1, 2, 3, 4, 5, 6, 7, 8)),
        Arguments.of(
            "sql",
            (DatasetReader)
                (dataset, allocator) -> {
                  try (ArrowReader reader =
                      dataset.sql("SELECT d FROM dataset WHERE id > 6").intoBatchRecords()) {
                    return readDecimals(reader);
                  }
                },
            decimals(7, 8)));
  }

  /**
   * Arrow Java has no 32 or 64-bit decimal vector, so every read path hands Decimal32 data to Java
   * as Decimal128, while schema-only calls keep the stored type.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("decimal32ReadPaths")
  void testDecimal32ReadsReachJavaAsDecimal128(
      String name, DatasetReader read, List<BigDecimal> expected, @TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("decimal32").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      createDecimal32Dataset(path, allocator);
      try (Dataset dataset = Dataset.open(path, allocator)) {
        // The path's own read comes first, so a path that skips the widening fails here.
        assertEquals(expected, read.read(dataset, allocator));
        assertEquals(new ArrowType.Decimal(9, 2, 32), dataset.getSchema().findField("d").getType());
        LanceField lanceD =
            dataset.getLanceSchema().fields().stream()
                .filter(f -> f.getName().equals("d"))
                .findFirst()
                .orElseThrow(IllegalStateException::new);
        assertEquals(new ArrowType.Decimal(9, 2, 32), lanceD.getType());
        try (LanceScanner scanner = dataset.newScan()) {
          assertEquals(new ArrowType.Decimal(9, 2, 128), scanner.schema().findField("d").getType());
        }
      }
    }
  }

  interface DatasetWriter {
    void write(String path, BufferAllocator allocator, VectorSchemaRoot data) throws Exception;
  }

  @Test
  void testWriteDecimal128IpcWithEightByteAlignment(@TempDir Path tempDir) throws Exception {
    int rowsPerBatch = 67;
    int batchCount = 2;
    BigDecimal amount = new BigDecimal("12345.678");
    Schema schema =
        new Schema(
            Arrays.asList(
                Field.nullable("id", new ArrowType.Int(32, true)),
                Field.nullable("u8", new ArrowType.Int(8, false)),
                Field.nullable("amount", new ArrowType.Decimal(20, 3, 128))));
    try (BufferAllocator allocator = new RootAllocator()) {
      ByteArrayOutputStream out = new ByteArrayOutputStream();
      try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
          ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
        IntVector ids = (IntVector) root.getVector("id");
        UInt1Vector bytes = (UInt1Vector) root.getVector("u8");
        DecimalVector amounts = (DecimalVector) root.getVector("amount");
        writer.start();
        for (int batch = 0; batch < batchCount; batch++) {
          for (int i = 0; i < rowsPerBatch; i++) {
            int id = batch * rowsPerBatch + i;
            ids.setSafe(i, id);
            bytes.setSafe(i, i);
            if (id % 11 == 0) {
              amounts.setNull(i);
            } else {
              amounts.setSafe(i, amount.add(BigDecimal.valueOf(id, 3)));
            }
          }
          root.setRowCount(rowsPerBatch);
          writer.writeBatch();
        }
        writer.end();
      }

      byte[] ipc = out.toByteArray();
      try (ArrowStreamReader reader =
          new ArrowStreamReader(new ByteArrayInputStream(ipc), allocator)) {
        int batches = 0;
        while (reader.loadNextBatch()) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          for (FieldVector vector : root.getFieldVectors()) {
            vector.validateFull();
          }
          // The UInt1 buffer places the decimal values at an 8-byte IPC boundary.
          assertEquals(8L, root.getVector("amount").getDataBufferAddress() % 16);
          assertEquals(rowsPerBatch, root.getRowCount());
          batches++;
        }
        assertEquals(batchCount, batches);
      }

      try (ArrowStreamReader reader =
              new ArrowStreamReader(new ByteArrayInputStream(ipc), allocator);
          Dataset dataset =
              Dataset.write()
                  .allocator(allocator)
                  .reader(reader)
                  .uri(tempDir.resolve("decimal128").toString())
                  .dataStorageVersion("2.1")
                  .maxRowsPerFile(rowsPerBatch)
                  .maxRowsPerGroup(rowsPerBatch)
                  .execute();
          LanceScanner scanner = dataset.newScan();
          ArrowReader result = scanner.scanBatches()) {
        assertEquals(batchCount * rowsPerBatch, dataset.countRows());
        assertEquals(batchCount, dataset.getFragments().size());
        boolean[] seen = new boolean[batchCount * rowsPerBatch];
        int rows = 0;
        while (result.loadNextBatch()) {
          VectorSchemaRoot root = result.getVectorSchemaRoot();
          IntVector ids = (IntVector) root.getVector("id");
          UInt1Vector bytes = (UInt1Vector) root.getVector("u8");
          DecimalVector amounts = (DecimalVector) root.getVector("amount");
          for (int i = 0; i < root.getRowCount(); i++) {
            int id = ids.get(i);
            assertFalse(seen[id]);
            seen[id] = true;
            assertEquals(id % rowsPerBatch, bytes.get(i));
            assertEquals(
                id % 11 == 0 ? null : amount.add(BigDecimal.valueOf(id, 3)), amounts.getObject(i));
            rows++;
          }
        }
        assertEquals(batchCount * rowsPerBatch, rows);
      }
    }
  }

  /**
   * A stream with only a schema. Arrow Java cannot read back its own Decimal(p, s, 32) IPC, and the
   * rejection happens on the schema before any batch is read.
   */
  private static final class SchemaOnlyReader extends ArrowReader {
    private final Schema schema;
    private volatile boolean requestedBatch;

    SchemaOnlyReader(BufferAllocator allocator, Schema schema) {
      super(allocator);
      this.schema = schema;
    }

    @Override
    public boolean loadNextBatch() {
      requestedBatch = true;
      return false;
    }

    @Override
    public long bytesRead() {
      return 0;
    }

    @Override
    protected void closeReadSource() {}

    @Override
    protected Schema readSchema() {
      return schema;
    }
  }

  private static ArrowArrayStream exportStream(VectorSchemaRoot root, BufferAllocator allocator) {
    ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator);
    Data.exportArrayStream(allocator, new SchemaOnlyReader(allocator, root.getSchema()), stream);
    return stream;
  }

  private static WriteParams appendNext() {
    return new WriteParams.Builder()
        .withMode(WriteParams.WriteMode.APPEND)
        .withDataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_NEXT)
        .build();
  }

  static Stream<Arguments> decimal32WritePaths() {
    return Stream.of(
        Arguments.of(
            "fragmentFromRoot",
            (DatasetWriter)
                (path, allocator, data) -> Fragment.create(path, allocator, data, appendNext())),
        Arguments.of(
            "fragmentFromStream",
            (DatasetWriter)
                (path, allocator, data) -> {
                  try (ArrowArrayStream stream = exportStream(data, allocator)) {
                    Fragment.create(path, stream, appendNext());
                  }
                }),
        Arguments.of(
            "datasetFromStream",
            (DatasetWriter)
                (path, allocator, data) -> {
                  try (ArrowArrayStream stream = exportStream(data, allocator)) {
                    Dataset.create(allocator, stream, path, appendNext()).close();
                  }
                }),
        Arguments.of(
            "mergeInsert",
            (DatasetWriter)
                (path, allocator, data) -> {
                  try (Dataset dataset = Dataset.open(path, allocator);
                      ArrowArrayStream stream = exportStream(data, allocator)) {
                    dataset.mergeInsert(
                        new MergeInsertParams(Collections.singletonList("id")), stream);
                  }
                }),
        Arguments.of(
            "fragmentMergeColumns",
            (DatasetWriter)
                (path, allocator, data) -> {
                  try (Dataset dataset = Dataset.open(path, allocator);
                      ArrowArrayStream stream = exportStream(data, allocator)) {
                    dataset.getFragments().get(0).mergeColumns(stream, "id", "id");
                  }
                }),
        Arguments.of(
            "fragmentUpdateColumns",
            (DatasetWriter)
                (path, allocator, data) -> {
                  try (Dataset dataset = Dataset.open(path, allocator);
                      ArrowArrayStream stream = exportStream(data, allocator)) {
                    dataset.getFragments().get(0).updateColumns(stream);
                  }
                }),
        Arguments.of(
            "fragmentAddColumns",
            (DatasetWriter)
                (path, allocator, data) -> {
                  try (Dataset dataset = Dataset.open(path, allocator);
                      ArrowArrayStream stream = exportStream(data, allocator)) {
                    dataset.getFragments().get(0).addColumns(stream, Optional.empty());
                  }
                }),
        Arguments.of(
            "addColumns",
            (DatasetWriter)
                (path, allocator, data) -> {
                  try (Dataset dataset = Dataset.open(path, allocator);
                      ArrowArrayStream stream = exportStream(data, allocator)) {
                    dataset.addColumns(stream, Optional.empty());
                  }
                }),
        Arguments.of(
            "addColumnsWithTarget",
            (DatasetWriter)
                (path, allocator, data) -> {
                  try (Dataset dataset = Dataset.open(path, allocator);
                      ArrowArrayStream stream = exportStream(data, allocator)) {
                    dataset.addColumns(
                        stream,
                        new Schema(List.of(data.getSchema().findField("d"))),
                        Optional.empty());
                  }
                }));
  }

  /**
   * Arrow Java fills a Decimal(p, s, 32) buffer with 16-byte values, so every write path rejects it
   * before reading any value.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("decimal32WritePaths")
  void testDecimal32WritesFromJavaAreRejected(
      String name, DatasetWriter write, @TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("decimal32").toString();
    Schema schema =
        new Schema(
            Arrays.asList(
                Field.nullable("id", new ArrowType.Int(32, true)),
                Field.nullable("d", new ArrowType.Decimal(9, 2, 32))));
    try (BufferAllocator allocator = new RootAllocator()) {
      createDecimal32Dataset(path, allocator);
      try (VectorSchemaRoot data = VectorSchemaRoot.create(schema, allocator)) {
        data.allocateNew();
        data.setRowCount(0);
        UnsupportedOperationException error =
            assertThrows(
                UnsupportedOperationException.class, () -> write.write(path, allocator, data));
        assertTrue(error.getMessage().contains("Column 'd'"), error.getMessage());
        assertTrue(error.getMessage().contains("Decimal128"), error.getMessage());
      }
      try (Dataset dataset = Dataset.open(path, allocator)) {
        assertEquals(8, dataset.countRows());
      }
    }
  }

  private static ArrowArrayStream decimal128Stream(
      BufferAllocator allocator, int precision, int[] ids, String... values) throws IOException {
    return decimal128Stream(allocator, precision, ids.length, ids, values);
  }

  private static ArrowArrayStream decimal128Stream(
      BufferAllocator allocator, int precision, int rowsPerBatch, int[] ids, String... values)
      throws IOException {
    Schema schema =
        new Schema(
            Arrays.asList(
                Field.nullable("id", new ArrowType.Int(32, true)),
                Field.nullable("d", new ArrowType.Decimal(precision, 2, 128))));
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      IntVector idVector = (IntVector) root.getVector("id");
      DecimalVector dVector = (DecimalVector) root.getVector("d");
      try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
        writer.start();
        for (int offset = 0; offset < ids.length; offset += rowsPerBatch) {
          int rowCount = Math.min(rowsPerBatch, ids.length - offset);
          for (int row = 0; row < rowCount; row++) {
            idVector.setSafe(row, ids[offset + row]);
            dVector.setSafe(row, new BigDecimal(values[offset + row]));
          }
          root.setRowCount(rowCount);
          writer.writeBatch();
        }
        writer.end();
      }
    }
    ArrowStreamReader reader =
        new ArrowStreamReader(new ByteArrayInputStream(out.toByteArray()), allocator);
    ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator);
    Data.exportArrayStream(allocator, reader, stream);
    return stream;
  }

  private static Dataset createDecimalBackfillDataset(
      Path path, BufferAllocator allocator, String version, int rows, int rowsPerFile) {
    ArrowType.Int intType = new ArrowType.Int(32, true);
    Schema schema =
        new Schema(
            List.of(
                Field.nullable("id", intType),
                Field.nullable("obsolete", intType),
                Field.nullable("kept", intType)));
    String uri = path.toString();
    Dataset empty =
        Dataset.write()
            .uri(uri)
            .allocator(allocator)
            .schema(schema)
            .dataStorageVersion(version)
            .execute();
    if (rows == 0) {
      return empty;
    }
    try (empty;
        VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      IntVector ids = (IntVector) root.getVector("id");
      IntVector obsolete = (IntVector) root.getVector("obsolete");
      IntVector kept = (IntVector) root.getVector("kept");
      for (int row = 0; row < rows; row++) {
        ids.setSafe(row, row);
        obsolete.setSafe(row, row);
        kept.setSafe(row, 1000 + row);
      }
      root.setRowCount(rows);
      List<FragmentMetadata> fragments =
          Fragment.write()
              .datasetUri(uri)
              .allocator(allocator)
              .data(root)
              .mode(WriteParams.WriteMode.APPEND)
              .dataStorageVersion(version)
              .maxRowsPerFile(rowsPerFile)
              .execute();
      return Dataset.commit(
          allocator, uri, new FragmentOperation.Append(fragments), Optional.of(empty.version()));
    }
  }

  private static ArrowArrayStream decimalBackfillStream(
      BufferAllocator allocator, boolean keyed, int rowsPerBatch, String... values)
      throws IOException {
    ArrowType.Int intType = new ArrowType.Int(32, true);
    List<Field> fields = new ArrayList<>();
    if (keyed) {
      fields.add(Field.nullable("right_id", intType));
    }
    fields.add(Field.nullable("d", new ArrowType.Decimal(38, 2, 128)));
    fields.add(Field.nullable("tag", intType));
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (VectorSchemaRoot root = VectorSchemaRoot.create(new Schema(fields), allocator);
        ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
      root.allocateNew();
      IntVector rightIds = (IntVector) root.getVector("right_id");
      DecimalVector decimals = (DecimalVector) root.getVector("d");
      IntVector tags = (IntVector) root.getVector("tag");
      writer.start();
      for (int offset = 0; offset < values.length; offset += rowsPerBatch) {
        int rowCount = Math.min(rowsPerBatch, values.length - offset);
        for (int row = 0; row < rowCount; row++) {
          if (rightIds != null) {
            rightIds.setSafe(row, offset + row);
          }
          String value = values[offset + row];
          if (value == null) {
            decimals.setNull(row);
          } else {
            decimals.setSafe(row, new BigDecimal(value));
          }
          tags.setSafe(row, 100 + offset + row);
        }
        root.setRowCount(rowCount);
        writer.writeBatch();
      }
      writer.end();
    }
    ArrowStreamReader reader =
        new ArrowStreamReader(new ByteArrayInputStream(out.toByteArray()), allocator);
    ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator);
    Data.exportArrayStream(allocator, reader, stream);
    return stream;
  }

  private static void addDecimalColumns(
      Dataset dataset, String writer, ArrowArrayStream stream, Schema target) {
    if (writer.equals("dataset")) {
      dataset.addColumns(stream, target, Optional.of(1L));
      return;
    }
    commitDecimalColumns(dataset, stageDecimalColumns(dataset, writer, stream, target));
  }

  private static FragmentMergeResult stageDecimalColumns(
      Dataset dataset, String writer, ArrowArrayStream stream, Schema target) {
    Fragment fragment = dataset.getFragments().get(0);
    return writer.equals("merge")
        ? fragment.mergeColumns(stream, "id", "right_id", target)
        : fragment.addColumns(stream, target, Optional.of(1L));
  }

  private static void commitDecimalColumns(Dataset dataset, FragmentMergeResult result) {
    Merge merge =
        Merge.builder()
            .fragments(List.of(result.getFragmentMetadata()))
            .schema(result.getSchema().asArrowSchemaWithFieldIds())
            .build();
    try (Transaction transaction =
            new Transaction.Builder().readVersion(dataset.version()).operation(merge).build();
        Dataset committed = new CommitBuilder(dataset).execute(transaction)) {
      assertEquals(dataset.version() + 1, committed.version());
    }
  }

  @ParameterizedTest
  @CsvSource({"dataset, 32, 9", "fragment, 64, 18", "merge, 32, 9"})
  void testAddDecimalColumnsWithTargetSchema(
      String writer, int bitWidth, int precision, @TempDir Path tempDir) throws Exception {
    Path path = tempDir.resolve("decimal_backfill");
    boolean keyed = writer.equals("merge");
    int rowsPerFile = writer.equals("dataset") ? 2 : 4;
    ArrowType.Decimal targetType = new ArrowType.Decimal(precision, 2, bitWidth);
    Schema target = new Schema(List.of(Field.nullable("d", targetType)));
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            createDecimalBackfillDataset(
                path, allocator, LanceConstants.FILE_FORMAT_VERSION_NEXT, 4, rowsPerFile)) {
      dataset.dropColumns(List.of("obsolete"));
      if (!keyed) {
        dataset.delete("id = 1");
      }
      long version = dataset.version();
      try (ArrowArrayStream stream =
          decimalBackfillStream(allocator, keyed, 2, "-12.34", null, "34.56")) {
        addDecimalColumns(dataset, writer, stream, target);
      }

      try (Dataset committed = Dataset.open(path.toString(), allocator);
          LanceScanner scanner = committed.newScan();
          ArrowReader reader = scanner.scanBatches()) {
        assertEquals(version + 1, committed.version());
        assertEquals(targetType, committed.getSchema().findField("d").getType());
        assertEquals(new ArrowType.Int(32, true), committed.getSchema().findField("tag").getType());
        assertArrayEquals(
            new int[] {0, 2, 3, 4},
            committed.getLanceSchema().fields().stream().mapToInt(LanceField::getId).toArray());
        for (Fragment fragment : committed.getFragments()) {
          assertTrue(
              fragment.metadata().getFiles().stream()
                  .anyMatch(file -> Arrays.equals(file.getFields(), new int[] {3, 4})));
        }

        List<String> rows = new ArrayList<>();
        while (reader.loadNextBatch()) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          assertEquals(
              new ArrowType.Decimal(precision, 2, 128), root.getSchema().findField("d").getType());
          IntVector ids = (IntVector) root.getVector("id");
          IntVector kept = (IntVector) root.getVector("kept");
          DecimalVector decimals = (DecimalVector) root.getVector("d");
          IntVector tags = (IntVector) root.getVector("tag");
          for (int row = 0; row < root.getRowCount(); row++) {
            rows.add(
                ids.get(row)
                    + "="
                    + kept.get(row)
                    + ","
                    + decimals.getObject(row)
                    + ","
                    + tags.getObject(row));
          }
        }
        Collections.sort(rows);
        assertEquals(
            keyed
                ? List.of(
                    "0=1000,-12.34,100", "1=1001,null,101", "2=1002,34.56,102", "3=1003,null,null")
                : List.of("0=1000,-12.34,100", "2=1002,null,101", "3=1003,34.56,102"),
            rows);
      }
    }
  }

  private static Set<Path> decimalBackfillFiles(Path path) throws IOException {
    Path data = path.resolve("data");
    if (!Files.exists(data)) {
      return Set.of();
    }
    try (Stream<Path> files = Files.walk(data)) {
      return files.filter(Files::isRegularFile).collect(Collectors.toSet());
    }
  }

  @ParameterizedTest
  @CsvSource({
    "dataset, 32, 9, 10000000.00",
    "fragment, 64, 18, 10000000000000000.00",
    "merge, 32, 9, 10000000.00"
  })
  void testDecimalBackfillOverflowPreservesDataset(
      String writer, int bitWidth, int precision, String overflow, @TempDir Path tempDir)
      throws Exception {
    Path path = tempDir.resolve("decimal_backfill_overflow");
    int rowsPerFile = writer.equals("dataset") ? 2 : 4;
    Schema target =
        new Schema(List.of(Field.nullable("d", new ArrowType.Decimal(precision, 2, bitWidth))));
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            createDecimalBackfillDataset(
                path, allocator, LanceConstants.FILE_FORMAT_VERSION_NEXT, 4, rowsPerFile)) {
      long version = dataset.version();
      Schema before = dataset.getSchema();
      Set<Path> files = decimalBackfillFiles(path);
      assertEquals(4 / rowsPerFile, dataset.getFragments().size());
      try (ArrowArrayStream stream =
          decimalBackfillStream(
              allocator,
              writer.equals("merge"),
              rowsPerFile == 2 ? 2 : 1,
              "1.00",
              rowsPerFile == 2 ? "2.00" : overflow,
              overflow,
              "4.00")) {
        IllegalArgumentException error =
            assertThrows(
                IllegalArgumentException.class,
                () -> addDecimalColumns(dataset, writer, stream, target));
        assertTrue(
            error.getMessage().contains("Column 'd' cannot be narrowed"), error.getMessage());
        assertTrue(
            error.getMessage().contains("Decimal" + bitWidth + "(" + precision + ", 2)"),
            error.getMessage());
      }
      assertEquals(files, decimalBackfillFiles(path));
      try (Dataset reopened = Dataset.open(path.toString(), allocator)) {
        assertEquals(version, reopened.version());
        assertEquals(before, reopened.getSchema());
        assertEquals(4, reopened.countRows());
      }
    }
  }

  static Stream<Arguments> invalidDecimalBackfillTargets() {
    ArrowType.Decimal decimal = new ArrowType.Decimal(9, 2, 32);
    Field value = Field.nullable("d", decimal);
    return Stream.of(
        Arguments.of(new Schema(List.of(value, value)), "declared more than once"),
        Arguments.of(new Schema(List.of(Field.nullable("missing", decimal))), "missing"),
        Arguments.of(new Schema(List.of(Field.nullable("tag", decimal))), "expected Decimal128"),
        Arguments.of(
            new Schema(List.of(Field.nullable("d", new ArrowType.Decimal(9, 1, 32)))),
            "same scale"),
        Arguments.of(
            new Schema(List.of(Field.nullable("d", new ArrowType.Decimal(9, 2, 16)))), "Decimal16"),
        Arguments.of(
            new Schema(List.of(Field.nullable("d", new ArrowType.Decimal(300, 2, 32)))),
            "Decimal32(300, 2)"),
        Arguments.of(
            new Schema(List.of(Field.nullable("d", new ArrowType.Decimal(10, 2, 32)))),
            "Decimal32(10, 2)"),
        Arguments.of(
            new Schema(List.of(Field.nullable("d", new ArrowType.Decimal(9, -1, 32)))), "negative"),
        Arguments.of(
            new Schema(List.of(Field.nullable("d", ArrowType.List.INSTANCE))),
            "plain top-level decimal"),
        Arguments.of(
            new Schema(List.of(Field.nullable("d", new OpaqueType(decimal, "opaque", "test")))),
            "plain top-level decimal"),
        Arguments.of(new Schema(List.of(Field.nullable("d\0suffix", decimal))), "without NUL"),
        Arguments.of(new Schema(List.of(Field.nullable("d" + (char) 0xd800, decimal))), "UTF-8"));
  }

  @ParameterizedTest(name = "{1}")
  @MethodSource("invalidDecimalBackfillTargets")
  void testInvalidDecimalBackfillTargetBeforeReading(
      Schema target, String message, @TempDir Path tempDir) throws Exception {
    Path path = tempDir.resolve("invalid_target");
    Schema source =
        new Schema(
            List.of(
                Field.nullable("d", new ArrowType.Decimal(38, 2, 128)),
                Field.nullable("tag", new ArrowType.Int(32, true))));
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            createDecimalBackfillDataset(
                path, allocator, LanceConstants.FILE_FORMAT_VERSION_NEXT, 0, 1);
        ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
      SchemaOnlyReader reader = new SchemaOnlyReader(allocator, source);
      Data.exportArrayStream(allocator, reader, stream);
      long version = dataset.version();
      try {
        IllegalArgumentException error =
            assertThrows(
                IllegalArgumentException.class,
                () -> dataset.addColumns(stream, target, Optional.empty()));
        assertTrue(error.getMessage().contains(message), error.getMessage());
        assertFalse(reader.requestedBatch);
        assertEquals(version, dataset.version());
      } finally {
        if (stream.snapshot().release != 0) {
          stream.release();
        }
      }
    }
  }

  @Test
  void testMergeJoinKeyCannotBeDeclaredAsNewDecimalColumn(@TempDir Path tempDir) throws Exception {
    Path path = tempDir.resolve("merge_key");
    Schema target =
        new Schema(List.of(Field.nullable("right_id", new ArrowType.Decimal(9, 2, 32))));
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            createDecimalBackfillDataset(
                path, allocator, LanceConstants.FILE_FORMAT_VERSION_NEXT, 1, 1);
        ArrowArrayStream stream = decimalBackfillStream(allocator, true, 1, "1.00")) {
      IllegalArgumentException error =
          assertThrows(
              IllegalArgumentException.class,
              () -> dataset.getFragments().get(0).mergeColumns(stream, "id", "right_id", target));
      assertTrue(error.getMessage().contains("right join key"), error.getMessage());
    }
  }

  @ParameterizedTest
  @ValueSource(ints = {0, 1})
  void testDecimalBackfillRequiresVersion23(int rows, @TempDir Path tempDir) throws Exception {
    Path path = tempDir.resolve("decimal_backfill_v22");
    Schema target = new Schema(List.of(Field.nullable("d", new ArrowType.Decimal(9, 2, 32))));
    String[] values = rows == 0 ? new String[0] : new String[] {"1.00"};
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDecimalBackfillDataset(path, allocator, "2.2", rows, 1);
        ArrowArrayStream stream = decimalBackfillStream(allocator, false, 1, values)) {
      long version = dataset.version();
      Schema before = dataset.getSchema();
      Set<Path> files = decimalBackfillFiles(path);
      IllegalArgumentException error =
          assertThrows(
              IllegalArgumentException.class,
              () -> dataset.addColumns(stream, target, Optional.empty()));
      assertTrue(
          error.getMessage().contains("require data storage version 2.3"), error.getMessage());
      assertEquals(files, decimalBackfillFiles(path));
      try (Dataset reopened = Dataset.open(path.toString(), allocator)) {
        assertEquals(version, reopened.version());
        assertEquals(before, reopened.getSchema());
      }
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"dataset", "fragment", "merge"})
  void testDecimalBackfillTargetIsIndependentOfFormatLocale(String writer, @TempDir Path tempDir)
      throws Exception {
    Path path = tempDir.resolve("locale_backfill");
    boolean keyed = writer.equals("merge");
    ArrowType.Decimal targetType = new ArrowType.Decimal(18, 2, 64);
    Schema target = new Schema(List.of(Field.nullable("d", targetType)));
    try (BufferAllocator allocator = new RootAllocator();
        ArrowArrayStream input = decimalBackfillStream(allocator, keyed, 1, "12.34");
        Dataset source =
            Dataset.write()
                .allocator(allocator)
                .uri(tempDir.resolve("locale_source").toString())
                .stream(input)
                .execute();
        Dataset dataset =
            createDecimalBackfillDataset(
                path, allocator, LanceConstants.FILE_FORMAT_VERSION_NEXT, 1, 1);
        LanceScanner scanner = source.newScan();
        ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
      scanner.exportArrowStream(stream.memoryAddress());
      Locale original = Locale.getDefault(Locale.Category.FORMAT);
      FragmentMergeResult result = null;
      try {
        Locale.setDefault(Locale.Category.FORMAT, Locale.forLanguageTag("ar-EG-u-nu-arab"));
        if (writer.equals("dataset")) {
          dataset.addColumns(stream, target, Optional.empty());
        } else {
          result = stageDecimalColumns(dataset, writer, stream, target);
        }
      } finally {
        Locale.setDefault(Locale.Category.FORMAT, original);
      }
      if (result != null) {
        commitDecimalColumns(dataset, result);
      }
      try (Dataset reopened = Dataset.open(path.toString(), allocator);
          LanceScanner resultScan = reopened.newScan();
          ArrowReader resultReader = resultScan.scanBatches()) {
        assertEquals(targetType, reopened.getSchema().findField("d").getType());
        assertTrue(resultReader.loadNextBatch());
        VectorSchemaRoot root = resultReader.getVectorSchemaRoot();
        assertEquals(new ArrowType.Decimal(18, 2, 128), root.getSchema().findField("d").getType());
        assertEquals(new BigDecimal("12.34"), ((DecimalVector) root.getVector("d")).getObject(0));
      }
    }
  }

  @Test
  void testEmptyDecimalTargetAndAllNullDecimalColumn(@TempDir Path tempDir) throws Exception {
    Path path = tempDir.resolve("empty_decimal_target");
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            createDecimalBackfillDataset(
                path, allocator, LanceConstants.FILE_FORMAT_VERSION_NEXT, 1, 1);
        ArrowArrayStream stream = decimalBackfillStream(allocator, false, 1, "12.34")) {
      dataset.addColumns(stream, new Schema(List.of()), Optional.empty());
      assertEquals(new ArrowType.Decimal(38, 2, 128), dataset.getSchema().findField("d").getType());
      ArrowType.Decimal narrow = new ArrowType.Decimal(9, 2, 32);
      dataset.addColumns(new Schema(List.of(Field.nullable("all_null", narrow))));
      assertEquals(narrow, dataset.getSchema().findField("all_null").getType());
    }
  }

  /** Returns every row as a sorted {@code "id=d"} string, so duplicated ids stay visible. */
  private static List<String> readDecimalRows(String path, BufferAllocator allocator)
      throws Exception {
    List<String> rows = new ArrayList<>();
    try (Dataset dataset = Dataset.open(path, allocator);
        LanceScanner scanner = dataset.newScan();
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        assertEquals(new ArrowType.Decimal(9, 2, 128), root.getSchema().findField("d").getType());
        IntVector ids = (IntVector) root.getVector("id");
        DecimalVector d = (DecimalVector) root.getVector("d");
        for (int i = 0; i < root.getRowCount(); i++) {
          rows.add(ids.get(i) + "=" + d.getObject(i).toPlainString());
        }
      }
    }
    rows.sort(null);
    return rows;
  }

  private static List<String> sortedRows(String... rows) {
    List<String> result = new ArrayList<>(Arrays.asList(rows));
    result.sort(null);
    return result;
  }

  interface Decimal128Sink {
    void write(String path, BufferAllocator allocator, ArrowArrayStream stream) throws Exception;
  }

  private static String[] valuesFor(int[] ids) {
    return Arrays.stream(ids).mapToObj(id -> id * 10 + ".25").toArray(String[]::new);
  }

  private static List<String> decimal32DatasetRows() {
    return sortedRows(
        "1=1.00", "2=2.00", "3=3.00", "4=4.00", "5=5.00", "6=6.00", "7=7.00", "8=8.00");
  }

  private static void commitFragmentUpdate(Dataset dataset, FragmentUpdateResult result) {
    Update update =
        Update.builder()
            .updatedFragments(Collections.singletonList(result.getUpdatedFragment()))
            .fieldsModified(result.getFieldsModified())
            .updateMode(Optional.of(Update.UpdateMode.RewriteColumns))
            .build();
    try (Transaction txn =
            new Transaction.Builder().readVersion(dataset.version()).operation(update).build();
        Dataset updated = new CommitBuilder(dataset).execute(txn)) {
      assertEquals(dataset.version() + 1, updated.version());
    }
  }

  private static Stream<LanceField> selfAndDescendants(LanceField field) {
    return Stream.concat(
        Stream.of(field), field.getChildren().stream().flatMap(DatasetTest::selfAndDescendants));
  }

  /** The Decimal32 or Decimal64 fields of {@code schema}, at any depth, by dotted path. */
  private static Map<String, ArrowType> narrowDecimalPaths(Schema schema) {
    Map<String, ArrowType> paths = new TreeMap<>();
    schema.getFields().forEach(field -> collectNarrowDecimalPaths(field, "", paths));
    return paths;
  }

  private static void collectNarrowDecimalPaths(
      Field field, String prefix, Map<String, ArrowType> paths) {
    String path = prefix + field.getName();
    if (field.getType() instanceof ArrowType.Decimal
        && ((ArrowType.Decimal) field.getType()).getBitWidth() < 128) {
      paths.put(path, field.getType());
    }
    field.getChildren().forEach(child -> collectNarrowDecimalPaths(child, path + ".", paths));
  }

  private static void writeAndCommitDecimalFragment(Dataset dataset, WriteFragmentBuilder writer) {
    LanceSchema target = dataset.getLanceSchema();
    // The target keeps the stored type; only the data from Java is Decimal128.
    assertFalse(narrowDecimalPaths(target.asArrowSchemaWithFieldIds()).isEmpty());
    List<FragmentMetadata> fragments =
        writer
            .datasetUri(dataset.uri())
            .allocator(dataset.allocator())
            .schema(target)
            .writeParams(appendNext())
            .execute();
    assertEquals(1, fragments.size());
    // A 2.3 file lists its leaf fields in pre-order, under the dataset's field ids.
    assertArrayEquals(
        target.fields().stream()
            .flatMap(DatasetTest::selfAndDescendants)
            .filter(field -> field.getChildren().isEmpty())
            .mapToInt(LanceField::getId)
            .toArray(),
        fragments.get(0).getFiles().get(0).getFields());
    Dataset.commit(
            dataset.allocator(),
            dataset.uri(),
            new FragmentOperation.Append(fragments),
            Optional.of(dataset.version()))
        .close();
  }

  static Stream<Arguments> decimal128WritePaths() {
    List<String> mergedRows =
        sortedRows(
            "1=1.00", "2=2.00", "3=30.25", "4=4.00", "5=5.00", "6=6.00", "7=7.00", "8=8.00",
            "9=90.25");
    List<String> appendedRows =
        sortedRows(
            "1=1.00",
            "2=2.00",
            "3=3.00",
            "4=4.00",
            "5=5.00",
            "6=6.00",
            "7=7.00",
            "8=8.00",
            "9=90.25",
            "10=100.25");
    return Stream.of(
        Arguments.of(
            "mergeInsert",
            (Decimal128Sink)
                (path, allocator, stream) -> {
                  try (Dataset dataset = Dataset.open(path, allocator)) {
                    MergeInsertParams params =
                        new MergeInsertParams(Collections.singletonList("id"))
                            .withMatchedUpdateAll();
                    dataset.mergeInsert(params, stream).dataset().close();
                  }
                },
            new int[] {3, 9},
            mergedRows),
        Arguments.of(
            "mergeInsertUncommitted",
            (Decimal128Sink)
                (path, allocator, stream) -> {
                  MergeInsertParams params =
                      new MergeInsertParams(Collections.singletonList("id")).withMatchedUpdateAll();
                  try (Dataset dataset = Dataset.open(path, allocator);
                      UncommittedMergeInsertResult result =
                          dataset.mergeInsertUncommitted(params, stream)) {
                    new CommitBuilder(dataset).execute(result.transaction()).close();
                  }
                },
            new int[] {3, 9},
            mergedRows),
        Arguments.of(
            "datasetAppendFromStream",
            (Decimal128Sink)
                (path, allocator, stream) ->
                    Dataset.create(allocator, stream, path, appendNext()).close(),
            new int[] {9, 10},
            appendedRows),
        Arguments.of(
            "writeBuilderAppend",
            (Decimal128Sink)
                (path, allocator, stream) ->
                    Dataset.write().allocator(allocator).stream(stream)
                        .uri(path)
                        .mode(WriteParams.WriteMode.APPEND)
                        .dataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_NEXT)
                        .execute()
                        .close(),
            new int[] {9, 10},
            appendedRows),
        Arguments.of(
            "fragmentWithSchemaFromArray",
            (Decimal128Sink)
                (path, allocator, stream) -> {
                  try (Dataset dataset = Dataset.open(path, allocator);
                      ArrowReader reader = Data.importArrayStream(allocator, stream)) {
                    assertTrue(reader.loadNextBatch());
                    writeAndCommitDecimalFragment(
                        dataset, Fragment.write().data(reader.getVectorSchemaRoot()));
                  }
                },
            new int[] {9, 10},
            appendedRows),
        Arguments.of(
            "fragmentWithSchemaFromStream",
            (Decimal128Sink)
                (path, allocator, stream) -> {
                  try (Dataset dataset = Dataset.open(path, allocator)) {
                    writeAndCommitDecimalFragment(dataset, Fragment.write().data(stream));
                  }
                },
            new int[] {9, 10},
            appendedRows),
        Arguments.of(
            "fragmentUpdateColumns",
            (Decimal128Sink)
                (path, allocator, stream) -> {
                  try (Dataset dataset = Dataset.open(path, allocator)) {
                    commitFragmentUpdate(
                        dataset, dataset.getFragments().get(0).updateColumns(stream, "id", "id"));
                  }
                },
            new int[] {2, 4},
            sortedRows(
                "1=1.00", "2=20.25", "3=3.00", "4=40.25", "5=5.00", "6=6.00", "7=7.00", "8=8.00")));
  }

  /**
   * Java cannot build a Decimal32/64 vector, so it sends Decimal128 and lance-jni narrows it to the
   * column type by name. The source precision may be wider than the column's.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("decimal128WritePaths")
  void testDecimal128IsNarrowedIntoDecimal32Column(
      String name, Decimal128Sink write, int[] ids, List<String> expected, @TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("decimal32").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      createDecimal32Dataset(path, allocator);
      try (ArrowArrayStream stream = decimal128Stream(allocator, 18, ids, valuesFor(ids))) {
        write.write(path, allocator, stream);
      }
      assertEquals(expected, readDecimalRows(path, allocator));
    }
  }

  /**
   * Creates a 2.3 dataset with {@code id} 1..8, {@code s = {amount: id}} and {@code l = [id]},
   * where both decimals are stored as Decimal32(9, 2), in two fragments of four rows.
   */
  private static void createNestedDecimal32Dataset(String path, BufferAllocator allocator)
      throws Exception {
    createDecimal32Dataset(path, allocator);
    try (Dataset dataset = Dataset.open(path, allocator)) {
      dataset.addColumns(
          new SqlExpressions.Builder()
              .withExpression("s", "named_struct('amount', d)")
              .withExpression("l", "make_array(d)")
              .build(),
          Optional.empty());
      dataset.dropColumns(Collections.singletonList("d"));
      ArrowType decimal32 = new ArrowType.Decimal(9, 2, 32);
      assertEquals(
          Map.of("l.item", decimal32, "s.amount", decimal32),
          narrowDecimalPaths(dataset.getSchema()));
    }
  }

  private static Schema nestedDecimalSchema(ArrowType.Decimal decimal) {
    return new Schema(
        Arrays.asList(
            Field.nullable("id", new ArrowType.Int(32, true)),
            new Field(
                "s",
                FieldType.nullable(ArrowType.Struct.INSTANCE),
                Collections.singletonList(Field.nullable("amount", decimal))),
            new Field(
                "l",
                FieldType.nullable(ArrowType.List.INSTANCE),
                Collections.singletonList(Field.nullable("item", decimal)))));
  }

  /**
   * One batch with {@code s = {amount: value}} and {@code l = [value]} per id, as Decimal128(18,
   * 2). A null value makes {@code s} null while its hidden child keeps {@code hidden}.
   */
  private static ArrowArrayStream nestedDecimal128Stream(
      BufferAllocator allocator, int[] ids, String[] values, String hidden) throws IOException {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (VectorSchemaRoot root =
        VectorSchemaRoot.create(
            nestedDecimalSchema(new ArrowType.Decimal(18, 2, 128)), allocator)) {
      root.allocateNew();
      IntVector idVector = (IntVector) root.getVector("id");
      StructVector s = (StructVector) root.getVector("s");
      DecimalVector amount = (DecimalVector) s.getChild("amount");
      ListVector l = (ListVector) root.getVector("l");
      DecimalVector items = (DecimalVector) l.getDataVector();
      for (int row = 0; row < ids.length; row++) {
        idVector.setSafe(row, ids[row]);
        String value = values[row];
        amount.setSafe(row, new BigDecimal(value == null ? hidden : value));
        if (value == null) {
          s.setNull(row);
          l.setNull(row);
        } else {
          s.setIndexDefined(row);
          int start = l.startNewValue(row);
          items.setSafe(start, new BigDecimal(value));
          l.endValue(row, 1);
        }
      }
      for (int row = 0; row < ids.length; row++) {
        if (values[row] == null) {
          // The value under the null struct is still there for Lance to skip.
          assertFalse(amount.isNull(row));
          assertEquals(new BigDecimal(hidden), amount.getObject(row));
        }
      }
      root.setRowCount(ids.length);
      try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
        writer.start();
        writer.writeBatch();
        writer.end();
      }
    }
    ArrowStreamReader reader =
        new ArrowStreamReader(new ByteArrayInputStream(out.toByteArray()), allocator);
    ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator);
    Data.exportArrayStream(allocator, reader, stream);
    return stream;
  }

  /**
   * Returns every row as a sorted {@code "id=amount"} string, after checking that {@code l} holds
   * the same single value. A null {@code s} reads as {@code "id=null"}.
   */
  private static List<String> readNestedDecimalRows(String path, BufferAllocator allocator)
      throws Exception {
    List<String> rows = new ArrayList<>();
    try (Dataset dataset = Dataset.open(path, allocator);
        LanceScanner scanner = dataset.newScan();
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        ArrowType widened = new ArrowType.Decimal(9, 2, 128);
        assertEquals(widened, root.getSchema().findField("s").getChildren().get(0).getType());
        assertEquals(widened, root.getSchema().findField("l").getChildren().get(0).getType());
        IntVector ids = (IntVector) root.getVector("id");
        StructVector s = (StructVector) root.getVector("s");
        DecimalVector amount = (DecimalVector) s.getChild("amount");
        ListVector l = (ListVector) root.getVector("l");
        for (int i = 0; i < root.getRowCount(); i++) {
          if (s.isNull(i)) {
            assertTrue(l.isNull(i));
            rows.add(ids.get(i) + "=null");
            continue;
          }
          BigDecimal value = amount.getObject(i);
          assertEquals(Collections.singletonList(value), l.getObject(i));
          rows.add(ids.get(i) + "=" + value.toPlainString());
        }
      }
    }
    rows.sort(null);
    return rows;
  }

  /** Decimal128 inside a struct or a list is narrowed to the stored child type on every path. */
  @ParameterizedTest(name = "{0}")
  @MethodSource("decimal128WritePaths")
  void testDecimal128IsNarrowedInsideNestedColumns(
      String name, Decimal128Sink write, int[] ids, List<String> expected, @TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("nested").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      createNestedDecimal32Dataset(path, allocator);
      try (ArrowArrayStream stream = nestedDecimal128Stream(allocator, ids, valuesFor(ids), null)) {
        write.write(path, allocator, stream);
      }
      assertEquals(expected, readNestedDecimalRows(path, allocator));
    }
  }

  /** A nested value outside the child precision fails the write and names the field path. */
  @ParameterizedTest(name = "{0}")
  @MethodSource("decimal128WritePaths")
  void testNestedDecimal128OverflowFailsTheWrite(
      String name, Decimal128Sink write, int[] ids, List<String> ignored, @TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("nested").toString();
    String[] values = valuesFor(ids);
    values[0] = "10000000.00";
    try (BufferAllocator allocator = new RootAllocator()) {
      createNestedDecimal32Dataset(path, allocator);
      try (ArrowArrayStream stream = nestedDecimal128Stream(allocator, ids, values, null)) {
        IllegalArgumentException error =
            assertThrows(
                IllegalArgumentException.class, () -> write.write(path, allocator, stream));
        assertTrue(
            error.getMessage().contains("Column 's.amount' cannot be narrowed"),
            error.getMessage());
        assertTrue(error.getMessage().contains("Decimal32(9, 2)"), error.getMessage());
      }
      assertEquals(decimal32DatasetRows(), readNestedDecimalRows(path, allocator));
    }
  }

  /** A child value under a null struct is not visible, so it is not checked against the type. */
  @Test
  void testDecimal128UnderANullStructIsNotChecked(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("nested").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      createNestedDecimal32Dataset(path, allocator);
      try (ArrowArrayStream stream =
          nestedDecimal128Stream(
              allocator, new int[] {9, 10}, new String[] {"90.25", null}, "10000000.00")) {
        Dataset.create(allocator, stream, path, appendNext()).close();
      }
      List<String> expected = new ArrayList<>(decimal32DatasetRows());
      expected.add("10=null");
      expected.add("9=90.25");
      expected.sort(null);
      assertEquals(expected, readNestedDecimalRows(path, allocator));
    }
  }

  /** A value that does not fit the column's precision fails the write instead of becoming null. */
  @ParameterizedTest(name = "{0}")
  @MethodSource("decimal128WritePaths")
  void testDecimal128OverflowFailsTheWrite(
      String name, Decimal128Sink write, int[] ids, List<String> ignored, @TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("decimal32").toString();
    String[] values = valuesFor(ids);
    // Ten million at scale 2 needs 10 digits, one more than Decimal32(9, 2) holds.
    values[0] = "10000000.00";
    try (BufferAllocator allocator = new RootAllocator()) {
      createDecimal32Dataset(path, allocator);
      try (ArrowArrayStream stream = decimal128Stream(allocator, 18, ids, values)) {
        IllegalArgumentException error =
            assertThrows(
                IllegalArgumentException.class, () -> write.write(path, allocator, stream));
        assertTrue(
            error.getMessage().contains("Column 'd' cannot be narrowed"), error.getMessage());
        assertTrue(error.getMessage().contains("Decimal32(9, 2)"), error.getMessage());
      }
      assertEquals(decimal32DatasetRows(), readDecimalRows(path, allocator));
    }
  }

  @Test
  void testDecimal128FragmentStreamReportsOverflowAfterFirstBatch(@TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("decimal32").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      createDecimal32Dataset(path, allocator);
      try (Dataset dataset = Dataset.open(path, allocator);
          ArrowArrayStream stream =
              decimal128Stream(allocator, 18, 1, new int[] {9, 10}, "90.25", "10000000.00")) {
        WriteFragmentBuilder writer =
            Fragment.write()
                .datasetUri(path)
                .allocator(allocator)
                .data(stream)
                .schema(dataset.getLanceSchema())
                .writeParams(appendNext());
        IllegalArgumentException error =
            assertThrows(IllegalArgumentException.class, writer::execute);
        assertTrue(error.getMessage().contains("Decimal32(9, 2)"), error.getMessage());
      }
      assertEquals(decimal32DatasetRows(), readDecimalRows(path, allocator));
    }
  }

  @Test
  void testDecimal64FragmentUsesExplicitSchemaWithoutManifest(@TempDir Path tempDir)
      throws Exception {
    Schema schema =
        new Schema(
            List.of(
                Field.nullable("id", new ArrowType.Int(32, true)),
                Field.nullable("unused", new ArrowType.Int(32, true)),
                Field.nullable("d", new ArrowType.Decimal(18, 2, 64))));
    Path output = tempDir.resolve("worker");
    String value = "9876543210.32";
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            Dataset.write()
                .allocator(allocator)
                .uri(tempDir.resolve("dataset").toString())
                .schema(schema)
                .dataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_NEXT)
                .execute();
        ArrowArrayStream stream = decimal128Stream(allocator, 38, new int[] {1}, value)) {
      dataset.dropColumns(List.of("unused"));
      List<FragmentMetadata> fragments =
          Fragment.write()
              .datasetUri(output.toString())
              .allocator(allocator)
              .data(stream)
              .schema(dataset.getLanceSchema())
              .writeParams(appendNext())
              .execute();

      assertEquals(1, fragments.size());
      DataFile file = fragments.get(0).getFiles().get(0);
      assertArrayEquals(new int[] {0, 2}, file.getFields());
      try (LanceFileReader reader =
              LanceFileReader.open(
                  output.resolve("data").resolve(file.getPath()).toString(), allocator);
          ArrowReader batches = reader.readAll(List.of("d"), null, 1)) {
        assertEquals(new ArrowType.Decimal(18, 2, 128), reader.schema().findField("d").getType());
        assertTrue(batches.loadNextBatch());
        DecimalVector decimals = (DecimalVector) batches.getVectorSchemaRoot().getVector("d");
        assertEquals(new BigDecimal(value), decimals.getObject(0));
      }
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"Decimal128(18, 2)", "Decimal32(8, 2)"})
  void testDecimal128FragmentUpdateMatchesAliasedJoinKey(String keyType, @TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("decimal32").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      createDecimal32Dataset(path, allocator);
      try (Dataset dataset = Dataset.open(path, allocator)) {
        dataset.addColumns(
            new SqlExpressions.Builder()
                .withExpression("join_key", "arrow_cast(id, '" + keyType + "')")
                .build(),
            Optional.empty());
      }
      try (Dataset dataset = Dataset.open(path, allocator);
          ArrowArrayStream stream = decimal128Stream(allocator, 18, new int[] {20}, "2.00")) {
        commitFragmentUpdate(
            dataset, dataset.getFragments().get(0).updateColumns(stream, "join_key", "d"));
      }
      assertEquals(
          sortedRows(
              "1=1.00", "20=2.00", "3=3.00", "4=4.00", "5=5.00", "6=6.00", "7=7.00", "8=8.00"),
          readDecimalRows(path, allocator));
    }
  }

  /**
   * With no existing dataset there is no column type to narrow to, so Decimal32 is still refused.
   */
  @Test
  void testDecimal32AppendToMissingDatasetIsRejected(@TempDir Path tempDir) {
    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("d", new ArrowType.Decimal(9, 2, 32))));
    try (BufferAllocator allocator = new RootAllocator();
        VectorSchemaRoot data = VectorSchemaRoot.create(schema, allocator);
        ArrowArrayStream stream = exportStream(data, allocator)) {
      assertThrows(
          UnsupportedOperationException.class,
          () ->
              Dataset.create(
                  allocator, stream, tempDir.resolve("missing").toString(), appendNext()));
    }
  }

  @Test
  void testAddColumnsByBatchUdfReadsNarrowDecimal(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("batch-udf-decimal").toString();
    try (RootAllocator allocator = new RootAllocator()) {
      createDecimal32Dataset(path, allocator);
      try (Dataset dataset = Dataset.open(path, allocator)) {
        Schema schema =
            new Schema(
                Collections.singletonList(
                    Field.nullable("first_d", new ArrowType.Decimal(38, 2, 128))));
        dataset.addColumns(
            input -> {
              DecimalVector decimals = (DecimalVector) input.getVector("d");
              BigDecimal first = decimals.getObject(0);
              VectorSchemaRoot output = VectorSchemaRoot.create(schema, allocator);
              output.allocateNew();
              DecimalVector copy = (DecimalVector) output.getVector("first_d");
              for (int i = 0; i < input.getRowCount(); i++) {
                copy.setSafe(i, first);
              }
              output.setRowCount(input.getRowCount());
              return output;
            },
            schema,
            Optional.empty(),
            Optional.of(4L));
        try (LanceScanner scanner = dataset.newScan();
            ArrowReader reader = scanner.scanBatches()) {
          while (reader.loadNextBatch()) {
            VectorSchemaRoot root = reader.getVectorSchemaRoot();
            IntVector ids = (IntVector) root.getVector("id");
            DecimalVector copy = (DecimalVector) root.getVector("first_d");
            for (int i = 0; i < root.getRowCount(); i++) {
              assertEquals(
                  BigDecimal.valueOf(ids.get(i) <= 4 ? 1 : 5).setScale(2), copy.getObject(i));
            }
          }
        }
      }
    }
  }

  @Test
  void testAddColumnsByBatchUdfRejectsOutputSchemaMismatch(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("batch-udf-schema").toString();
    try (RootAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset fixture = new TestUtils.SimpleTestDataset(allocator, path);
      fixture.createEmptyDataset().close();
      try (Dataset dataset = fixture.write(1, 5)) {
        Field a = Field.nullable("a", new ArrowType.Int(32, true));
        Field b = Field.nullable("b", new ArrowType.Int(32, true));
        Schema declared = new Schema(Arrays.asList(a, b));
        Schema actual = new Schema(Arrays.asList(b, a));
        RuntimeException error =
            assertThrows(
                RuntimeException.class,
                () ->
                    dataset.addColumns(
                        input -> {
                          VectorSchemaRoot output = VectorSchemaRoot.create(actual, allocator);
                          output.allocateNew();
                          for (int i = 0; i < input.getRowCount(); i++) {
                            ((IntVector) output.getVector("a")).setSafe(i, 100);
                            ((IntVector) output.getVector("b")).setSafe(i, 200);
                          }
                          output.setRowCount(input.getRowCount());
                          return output;
                        },
                        declared,
                        Optional.empty(),
                        Optional.of(2L)));
        assertTrue(error.getMessage().contains("declared output schema"), error.getMessage());
        assertFalse(
            dataset.getSchema().getFields().stream().anyMatch(f -> f.getName().equals("a")));
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testAddColumnsByBatchUdfRejectsDeclaredFieldMismatch(boolean blob, @TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("batch-udf-field-contract").toString();
    try (RootAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset fixture = new TestUtils.SimpleTestDataset(allocator, path);
      fixture.createEmptyDataset().close();
      try (Dataset dataset = fixture.write(1, 1)) {
        ArrowType type = blob ? ArrowType.LargeBinary.INSTANCE : new ArrowType.Int(32, true);
        // Required Int32, or a blob-encoded field; the UDF returns a plain nullable field.
        Field declaredField =
            new Field(
                "added",
                new FieldType(
                    blob,
                    type,
                    null,
                    blob
                        ? Collections.singletonMap("lance-encoding:blob", "true")
                        : Collections.emptyMap()),
                Collections.emptyList());
        Schema declared = new Schema(Collections.singletonList(declaredField));
        Schema actual = new Schema(Collections.singletonList(Field.nullable("added", type)));
        long before = dataset.version();
        RuntimeException error =
            assertThrows(
                RuntimeException.class,
                () ->
                    dataset.addColumns(
                        input -> {
                          VectorSchemaRoot output = VectorSchemaRoot.create(actual, allocator);
                          output.allocateNew();
                          if (blob) {
                            ((LargeVarBinaryVector) output.getVector("added"))
                                .setSafe(0, new byte[] {1, 2, 3});
                          } else {
                            ((IntVector) output.getVector("added")).setNull(0);
                          }
                          output.setRowCount(input.getRowCount());
                          return output;
                        },
                        declared,
                        Optional.empty(),
                        Optional.empty()));
        assertTrue(error.getMessage().contains("declared output schema"), error.getMessage());
        assertEquals(before, dataset.version());
      }
    }
  }

  @Test
  @org.junit.jupiter.api.Timeout(60)
  void testAddColumnsByBatchUdfAllowsReentrantRead(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("batch-udf-reentry").toString();
    try (RootAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset fixture = new TestUtils.SimpleTestDataset(allocator, path);
      fixture.createEmptyDataset().close();
      try (Dataset dataset = fixture.write(1, 1)) {
        Schema schema =
            new Schema(
                Collections.singletonList(Field.nullable("copy", new ArrowType.Int(32, true))));
        dataset.addColumns(
            input -> {
              dataset.getSchema();
              VectorSchemaRoot output = VectorSchemaRoot.create(schema, allocator);
              output.allocateNew();
              output.setRowCount(input.getRowCount());
              return output;
            },
            schema,
            Optional.empty(),
            Optional.empty());
        assertTrue(
            dataset.getSchema().getFields().stream().anyMatch(f -> f.getName().equals("copy")));
      }
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"schema", "reader", "stream"})
  void testWriteDatasetBuilderOwnsAutoCreatedAllocator(String source, @TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("auto-alloc-" + source).toString();
    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));

    try (BufferAllocator inputAllocator = new RootAllocator()) {
      Dataset created;
      long expectedRows;
      if ("schema".equals(source)) {
        created =
            Dataset.write().schema(schema).uri(path).mode(WriteParams.WriteMode.CREATE).execute();
        expectedRows = 0;
      } else {
        expectedRows = 1;
        try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, inputAllocator)) {
          IntVector idVector = (IntVector) root.getVector("id");
          idVector.allocateNew(1);
          idVector.set(0, 42);
          idVector.setValueCount(1);
          root.setRowCount(1);
          ArrowReader reader = singleBatchReader(inputAllocator, root);
          if ("reader".equals(source)) {
            created =
                Dataset.write()
                    .reader(reader)
                    .uri(path)
                    .mode(WriteParams.WriteMode.CREATE)
                    .execute();
          } else {
            try (ArrowArrayStream stream = ArrowArrayStream.allocateNew(inputAllocator)) {
              Data.exportArrayStream(inputAllocator, reader, stream);
              created =
                  Dataset.write().stream(stream)
                      .uri(path)
                      .mode(WriteParams.WriteMode.CREATE)
                      .execute();
            }
          }
        }
      }

      try (Dataset owned = created) {
        BufferAllocator ownedAllocator = owned.allocator();
        assertNotNull(ownedAllocator);
        assertNotSame(inputAllocator, ownedAllocator);
        ownedAllocator.assertOpen();

        try (Dataset checkout = owned.checkoutVersion(1)) {
          BufferAllocator checkoutAllocator = checkout.allocator();
          assertNotSame(ownedAllocator, checkoutAllocator);
          owned.close();
          assertThrows(IllegalStateException.class, ownedAllocator::assertOpen);
          assertEquals(expectedRows, checkout.countRows());
          checkout.close();
          assertThrows(IllegalStateException.class, checkoutAllocator::assertOpen);
        }
      }
      inputAllocator.assertOpen();
    }
  }

  @Test
  void testWriteDatasetBuilderBorrowsCallerAllocator(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("borrowed-alloc").toString();
    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));

    try (BufferAllocator callerAllocator = new RootAllocator()) {
      try (Dataset ds =
          Dataset.write()
              .allocator(callerAllocator)
              .schema(schema)
              .uri(path)
              .mode(WriteParams.WriteMode.CREATE)
              .execute()) {
        assertSame(callerAllocator, ds.allocator());
        assertEquals(0, ds.countRows());
      }
      callerAllocator.assertOpen();
    }
  }

  @Test
  void testWriteDatasetBuilderFailureDoesNotLeakOrCorruptBuilder(@TempDir Path tempDir)
      throws Exception {
    String path1 = tempDir.resolve("fail-reused").toString();
    String path2 = tempDir.resolve("fail-second").toString();
    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));

    WriteDatasetBuilder builder = Dataset.write().schema(schema).mode(WriteParams.WriteMode.CREATE);
    assertThrows(IllegalArgumentException.class, builder::execute);

    BufferAllocator firstAllocator;
    try (Dataset first = builder.uri(path1).execute()) {
      firstAllocator = first.allocator();
      firstAllocator.assertOpen();
    }
    assertThrows(IllegalStateException.class, firstAllocator::assertOpen);

    // Repeating CREATE on the existing path fails natively; its auto-created allocator must close
    // cleanly without suppressed leak errors and leave the builder reusable.
    DatasetAlreadyExistsException existsError =
        assertThrows(DatasetAlreadyExistsException.class, builder::execute);
    assertEquals(0, existsError.getSuppressed().length);

    BufferAllocator secondAllocator;
    try (Dataset second = builder.uri(path2).execute()) {
      secondAllocator = second.allocator();
      assertNotSame(firstAllocator, secondAllocator);
      secondAllocator.assertOpen();
    }
    assertThrows(IllegalStateException.class, secondAllocator::assertOpen);
  }

  private static ArrowReader singleBatchReader(BufferAllocator allocator, VectorSchemaRoot root) {
    return new ArrowReader(allocator) {
      private boolean hasNext = true;

      @Override
      public boolean loadNextBatch() {
        if (hasNext) {
          hasNext = false;
          return true;
        }
        return false;
      }

      @Override
      public long bytesRead() {
        return 0;
      }

      @Override
      protected void closeReadSource() {}

      @Override
      protected Schema readSchema() {
        return root.getSchema();
      }

      @Override
      public VectorSchemaRoot getVectorSchemaRoot() {
        return root;
      }
    };
  }
}
