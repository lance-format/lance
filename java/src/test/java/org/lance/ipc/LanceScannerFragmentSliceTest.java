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

import org.lance.CommitBuilder;
import org.lance.Dataset;
import org.lance.Fragment;
import org.lance.FragmentMetadata;
import org.lance.FragmentOperation;
import org.lance.LanceConstants;
import org.lance.ReadOptions;
import org.lance.Session;
import org.lance.TestUtils;
import org.lance.Transaction;
import org.lance.WriteParams;
import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexType;
import org.lance.index.scalar.ScalarIndexParams;
import org.lance.operation.ReserveFragments;
import org.lance.update.UpdateParams;

import com.google.common.collect.ImmutableMap;
import org.apache.arrow.dataset.scanner.Scanner;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.UInt8Vector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LanceScannerFragmentSliceTest {

  @Test
  void testFragmentSliceValueSemanticsAndValidation() {
    FragmentSlice slice = new FragmentSlice(7, 11, 13);

    assertEquals(7, slice.getFragmentId());
    assertEquals(11, slice.getRowOffset());
    assertEquals(13, slice.getRowCount());
    assertEquals(slice, new FragmentSlice(7, 11, 13));
    assertEquals(slice.hashCode(), new FragmentSlice(7, 11, 13).hashCode());
    assertTrue(slice.toString().contains("fragmentId=7"));

    assertThrows(IllegalArgumentException.class, () -> new FragmentSlice(0, -1, 1));
    assertThrows(IllegalArgumentException.class, () -> new FragmentSlice(0, 0, -1));
    assertThrows(IllegalArgumentException.class, () -> new FragmentSlice(0, Long.MAX_VALUE, 1));
  }

  @Test
  void testScanOptionsPreserveFragmentSlices() {
    FragmentSlice slice = new FragmentSlice(7, 11, 13);
    ScanOptions options =
        new ScanOptions.Builder().fragmentSlices(Collections.singletonList(slice)).build();

    assertEquals(Collections.singletonList(slice), options.getFragmentSlices().orElseThrow());
    assertEquals(
        options.getFragmentSlices(), new ScanOptions.Builder(options).build().getFragmentSlices());
    assertTrue(options.toString().contains("fragmentSlices"));
  }

  @Test
  void testOverlappingSlicesAreMergedAcrossFragments(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(false);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 5, 6)) {
      List<Fragment> fragments = dataset.getFragments();
      int firstFragmentId = fragments.get(0).getId();
      int secondFragmentId = fragments.get(1).getId();
      ScanOptions options =
          new ScanOptions.Builder()
              .fragmentSlices(
                  Arrays.asList(
                      new FragmentSlice(firstFragmentId, 1, 3),
                      new FragmentSlice(firstFragmentId, 2, 2),
                      new FragmentSlice(secondFragmentId, 4, 2)))
              .columns(Collections.singletonList("id"))
              .build();

      try (LanceScanner scanner = dataset.newScan(options)) {
        assertEquals(Arrays.asList(1, 2, 3, 4, 5), readIds(scanner));
      }
    }
  }

  @Test
  void testFilterAndLimitApplyAfterSlices(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(false);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 8)) {
      int fragmentId = dataset.getFragments().get(0).getId();
      ScanOptions options =
          new ScanOptions.Builder()
              .fragmentSlices(Collections.singletonList(new FragmentSlice(fragmentId, 1, 5)))
              .columns(Collections.singletonList("id"))
              .filter("id >= 2")
              .limit(3)
              .build();

      try (LanceScanner scanner = dataset.newScan(options)) {
        assertEquals(Arrays.asList(2, 3, 4), readIds(scanner));
      }
    }
  }

  @Test
  void testFragmentScopesIntersectSlices(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(false);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 5, 6)) {
      List<Fragment> fragments = dataset.getFragments();
      int firstFragmentId = fragments.get(0).getId();
      int secondFragmentId = fragments.get(1).getId();
      ScanOptions options =
          new ScanOptions.Builder()
              .fragmentSlices(
                  Arrays.asList(
                      new FragmentSlice(firstFragmentId, 1, 3),
                      new FragmentSlice(secondFragmentId, 4, 2)))
              .fragmentIds(Collections.singletonList(secondFragmentId))
              .columns(Collections.singletonList("id"))
              .build();

      try (LanceScanner scanner = dataset.newScan(options)) {
        assertEquals(Arrays.asList(4, 5), readIds(scanner));
      }

      ScanOptions allSliceFragments =
          new ScanOptions.Builder(options)
              .fragmentIds(Arrays.asList(firstFragmentId, secondFragmentId))
              .build();
      try (LanceScanner scanner = fragments.get(0).newScan(allSliceFragments)) {
        assertEquals(Arrays.asList(1, 2, 3), readIds(scanner));
      }
    }
  }

  @Test
  void testDeletedRowsDoNotShiftPhysicalOffsets(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(true);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 8)) {
      assertTrue(dataset.hasStableRowIds());
      int fragmentId = dataset.getFragments().get(0).getId();
      dataset.delete("id = 2");
      ScanOptions options =
          new ScanOptions.Builder()
              .fragmentSlices(Collections.singletonList(new FragmentSlice(fragmentId, 1, 5)))
              .columns(Collections.singletonList("id"))
              .build();

      try (LanceScanner scanner = dataset.newScan(options)) {
        assertEquals(Arrays.asList(1, 3, 4, 5), readIds(scanner));
      }
    }
  }

  @Test
  void testCountScanRespectsSlices(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(true);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 8)) {
      int fragmentId = dataset.getFragments().get(0).getId();
      dataset.delete("id = 2");
      ScanOptions options =
          new ScanOptions.Builder()
              .fragmentSlices(Collections.singletonList(new FragmentSlice(fragmentId, 1, 5)))
              .columns(Collections.emptyList())
              .withRowId(true)
              .build();

      try (LanceScanner scanner = dataset.newScan(options);
          ArrowReader reader = scanner.scanBatches()) {
        long rowCount = 0;
        while (reader.loadNextBatch()) {
          rowCount += reader.getVectorSchemaRoot().getRowCount();
        }
        assertEquals(4, rowCount);
      }
    }
  }

  @Test
  void testIncludeDeletedRowsRespectsSlices(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(true);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 8)) {
      int fragmentId = dataset.getFragments().get(0).getId();
      dataset.delete("id = 2");
      ScanOptions options =
          new ScanOptions.Builder()
              .fragmentSlices(Collections.singletonList(new FragmentSlice(fragmentId, 1, 5)))
              .columns(Collections.singletonList("id"))
              .withRowId(true)
              .includeDeletedRows(true)
              .build();

      try (LanceScanner scanner = dataset.newScan(options);
          ArrowReader reader = scanner.scanBatches()) {
        assertTrue(reader.loadNextBatch());
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        IntVector ids = (IntVector) root.getVector("id");
        UInt8Vector rowIds = (UInt8Vector) root.getVector("_rowid");
        List<Integer> actualIds = new ArrayList<>();
        for (int index = 0; index < root.getRowCount(); index++) {
          actualIds.add(ids.get(index));
          assertEquals(index == 1, rowIds.isNull(index));
        }
        assertEquals(Arrays.asList(1, 2, 3, 4, 5), actualIds);
        assertFalse(reader.loadNextBatch());
      }
    }
  }

  @Test
  void testUpdatedStableIdsDoNotEscapePhysicalSlices(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(true);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 8)) {
      int originalFragmentId = dataset.getFragments().get(0).getId();
      try (Dataset updated =
          dataset
              .update(
                  new UpdateParams(ImmutableMap.of("name", "'updated'"))
                      .withWhere("id = 2 OR id = 3"))
              .getDataset()) {
        int replacementFragmentId =
            updated.getFragments().stream()
                .map(Fragment::getId)
                .filter(fragmentId -> fragmentId != originalFragmentId)
                .findFirst()
                .orElseThrow();
        ScanOptions options =
            new ScanOptions.Builder()
                .fragmentSlices(
                    Arrays.asList(
                        new FragmentSlice(originalFragmentId, 2, 1),
                        new FragmentSlice(replacementFragmentId, 1, 1)))
                .columns(Collections.singletonList("id"))
                .build();

        try (LanceScanner scanner = updated.newScan(options)) {
          assertEquals(Collections.singletonList(3), readIds(scanner));
        }
      }
    }
  }

  @Test
  void testEmptySlicesReturnNoRows(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(false);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 5)) {
      int fragmentId = dataset.getFragments().get(0).getId();
      ScanOptions zeroLengthSlice =
          new ScanOptions.Builder()
              .fragmentSlices(Collections.singletonList(new FragmentSlice(fragmentId, 5, 0)))
              .columns(Collections.singletonList("id"))
              .build();
      try (LanceScanner scanner = dataset.newScan(zeroLengthSlice)) {
        assertEquals(Collections.emptyList(), readIds(scanner));
      }

      ScanOptions emptySliceList =
          new ScanOptions.Builder()
              .fragmentSlices(Collections.emptyList())
              .columns(Collections.singletonList("id"))
              .build();
      try (LanceScanner scanner = dataset.newScan(emptySliceList)) {
        assertEquals(Collections.emptyList(), readIds(scanner));
      }
    }
  }

  @Test
  void testInvalidNativeSlicesAreRejected(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(false);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 5)) {
      int fragmentId = dataset.getFragments().get(0).getId();

      assertThrows(
          IllegalArgumentException.class,
          () ->
              dataset.newScan(
                  new ScanOptions.Builder()
                      .fragmentSlices(
                          Collections.singletonList(new FragmentSlice(fragmentId, 4, 2)))
                      .build()));
      assertThrows(
          IllegalArgumentException.class,
          () ->
              dataset.newScan(
                  new ScanOptions.Builder()
                      .fragmentSlices(Collections.singletonList(new FragmentSlice(999, 0, 1)))
                      .build()));
    }
  }

  @Test
  void testLegacyStorageRejectsSlices(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams =
        new WriteParams.Builder()
            .withDataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_LEGACY)
            .build();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 5);
        LanceScanner scanner =
            dataset.newScan(
                new ScanOptions.Builder()
                    .fragmentSlices(
                        Collections.singletonList(
                            new FragmentSlice(dataset.getFragments().get(0).getId(), 0, 2)))
                    .build())) {
      UnsupportedOperationException error =
          assertThrows(UnsupportedOperationException.class, scanner::scanBatches);
      assertTrue(error.getMessage().contains("legacy-storage"));
    }
  }

  @Test
  void testPlanSplitsPackFragmentsWithinScope(@TempDir Path tempDir) throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            createDataset(allocator, tempDir, stableStorageWriteParams(false), 9, 2, 1)) {
      List<Fragment> fragments = dataset.getFragments();
      int first = fragments.get(0).getId();
      int second = fragments.get(1).getId();
      int third = fragments.get(2).getId();
      SplitOptions noCaps = SplitOptions.builder().build();
      SplitOptions fourRows = SplitOptions.builder().maxRows(4).build();
      assertEquals(Optional.empty(), noCaps.getMaxRows());
      assertEquals(Optional.empty(), noCaps.getMaxBytes());
      assertEquals(Optional.empty(), noCaps.getIndexedMaxFragments());
      assertEquals(Optional.empty(), noCaps.getUnindexedMaxFragments());
      assertEquals(Optional.empty(), noCaps.getUnindexedMaxRows());
      assertEquals(Optional.empty(), noCaps.getUnindexedMaxBytes());
      assertEquals(Optional.of(4L), fourRows.getMaxRows());

      try (LanceScanner scanner = dataset.newScan(new ScanOptions.Builder().build())) {
        assertEquals(
            Arrays.asList(
                Collections.singletonList(new FragmentSlice(first, 0, 9)),
                Collections.singletonList(new FragmentSlice(second, 0, 2)),
                Collections.singletonList(new FragmentSlice(third, 0, 1))),
            scanner.planSplits(noCaps));
        assertEquals(
            Arrays.asList(
                Collections.singletonList(new FragmentSlice(first, 0, 4)),
                Collections.singletonList(new FragmentSlice(first, 4, 4)),
                Arrays.asList(
                    new FragmentSlice(first, 8, 1),
                    new FragmentSlice(second, 0, 2),
                    new FragmentSlice(third, 0, 1))),
            scanner.planSplits(fourRows));
        // Every row's share of its data file exceeds one byte.
        assertEquals(12, scanner.planSplits(SplitOptions.builder().maxBytes(1).build()).size());
      }

      ScanOptions scoped =
          new ScanOptions.Builder().fragmentIds(Arrays.asList(first, third)).build();
      try (LanceScanner scanner = dataset.newScan(scoped)) {
        assertEquals(
            Arrays.asList(
                Collections.singletonList(new FragmentSlice(first, 0, 4)),
                Collections.singletonList(new FragmentSlice(first, 4, 4)),
                Arrays.asList(new FragmentSlice(first, 8, 1), new FragmentSlice(third, 0, 1))),
            scanner.planSplits(fourRows));
      }
    }
  }

  @Test
  void testPlannedSplitsReturnUnsplitScan(@TempDir Path tempDir) throws Exception {
    // One write cut into fragments of 5, 5 and 2 rows keeps IDs distinct across fragments.
    WriteParams writeParams =
        new WriteParams.Builder()
            .withDataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_STABLE)
            .withMaxRowsPerFile(5)
            .build();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 12)) {
      assertEquals(3, dataset.getFragments().size());
      dataset.delete("id = 6");
      ScanOptions scan =
          new ScanOptions.Builder()
              .columns(Collections.singletonList("id"))
              .filter("id >= 2")
              .build();
      List<List<FragmentSlice>> splits;
      List<Integer> unsplit;
      try (LanceScanner planner = dataset.newScan(scan)) {
        splits = planner.planSplits(SplitOptions.builder().maxRows(4).build());
        unsplit = readIds(planner);
      }

      List<Integer> fromSplits = new ArrayList<>();
      for (List<FragmentSlice> split : splits) {
        ScanOptions task = new ScanOptions.Builder(scan).fragmentSlices(split).build();
        try (LanceScanner worker = dataset.newScan(task)) {
          fromSplits.addAll(readIds(worker));
        }
      }
      assertEquals(Arrays.asList(2, 3, 4, 5, 7, 8, 9, 10, 11), unsplit);
      assertEquals(unsplit, fromSplits);
    }
  }

  private static Stream<Arguments> partialStateScans() {
    return Stream.of(
        Arguments.of(
            "whole fragments",
            Optional.empty(),
            SplitOptions.builder().build(),
            MaterializationStyle.allEarly()),
        Arguments.of(
            "sliced",
            Optional.empty(),
            SplitOptions.builder().maxRows(4).build(),
            MaterializationStyle.allLate()),
        Arguments.of(
            "sliced with a filter",
            Optional.of("id >= 2"),
            SplitOptions.builder().maxRows(4).build(),
            MaterializationStyle.allEarlyExcept(Collections.singletonList("name"))));
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("partialStateScans")
  void testPartialStatesReturnUnsplitScan(
      String name,
      Optional<String> filter,
      SplitOptions caps,
      MaterializationStyle lateMaterialization,
      @TempDir Path tempDir)
      throws Exception {
    WriteParams writeParams =
        new WriteParams.Builder()
            .withDataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_STABLE)
            .withMaxRowsPerFile(5)
            .build();
    List<String> columns = Arrays.asList("id", "name");
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 12);
        Session session = Session.builder().build()) {
      dataset.delete("id = 6");
      dataset.createIndex(
          IndexOptions.builder(
                  Collections.singletonList("id"),
                  IndexType.BTREE,
                  IndexParams.builder()
                      .setScalarIndexParams(ScalarIndexParams.create("btree", "{}"))
                      .build())
              .build());
      ScanOptions.Builder scan = new ScanOptions.Builder().columns(columns);
      filter.ifPresent(scan::filter);
      List<byte[]> states = new ArrayList<>();
      List<Integer> unsplit;
      try (LanceScanner planner = dataset.newScan(scan.build())) {
        for (List<FragmentSlice> split : planner.planSplits(caps)) {
          states.add(dataset.serializePartialState(split));
        }
        unsplit = readIds(planner);
      }
      assertTrue(states.size() > 1, "splits: " + states.size());
      // Workers read the planned snapshot, not the latest version.
      dataset.delete("id = 11");

      ReadOptions readOptions = new ReadOptions.Builder().setSession(session).build();
      PartialScanOptions options =
          new PartialScanOptions.Builder()
              .batchSize(1)
              .batchReadahead(2)
              .fragmentReadahead(1)
              .ioBufferSize(1 << 20)
              .lateMaterialization(lateMaterialization)
              .build();
      List<Integer> fromStates = new ArrayList<>();
      for (byte[] state : states) {
        try (ArrowReader reader =
            LanceScanner.scanPartialState(
                allocator, tempDir.toString(), state, columns, filter, readOptions, options)) {
          VectorSchemaRoot root = reader.getVectorSchemaRoot();
          while (reader.loadNextBatch()) {
            assertTrue(root.getRowCount() <= 1, "batch rows: " + root.getRowCount());
            for (int index = 0; index < root.getRowCount(); index++) {
              int id = ((IntVector) root.getVector("id")).get(index);
              assertEquals("Person " + id, root.getVector("name").getObject(index).toString());
              fromStates.add(id);
            }
          }
        }
      }
      assertTrue(unsplit.contains(11), unsplit.toString());
      assertEquals(unsplit, fromStates);
    }
  }

  @Test
  void testPartialStateErrors(@TempDir Path tempDir) throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, stableStorageWriteParams(false), 3)) {
      int fragmentId = dataset.getFragments().get(0).getId();
      byte[] state = dataset.serializePartialState(List.of(new FragmentSlice(fragmentId, 0, 3)));
      String uri = tempDir.toString();
      List<String> columns = List.of("id");
      ReadOptions readOptions = new ReadOptions.Builder().build();
      PartialScanOptions options =
          new PartialScanOptions.Builder()
              .lateMaterialization(MaterializationStyle.heuristic())
              .build();

      assertThrows(
          IllegalArgumentException.class,
          () -> dataset.serializePartialState(List.of(new FragmentSlice(99, 0, 1))));
      byte[] truncated = Arrays.copyOf(state, state.length - 1);
      String truncatedError =
          assertThrows(
                  IllegalArgumentException.class,
                  () ->
                      LanceScanner.scanPartialState(
                          allocator,
                          uri,
                          truncated,
                          columns,
                          Optional.empty(),
                          readOptions,
                          options))
              .getMessage();
      assertTrue(truncatedError.contains("partial table state"), truncatedError);
      // Zero the first tag of the manifest embedded as the state's first field.
      byte[] corrupt = state.clone();
      int lengthEnd = 1;
      while ((corrupt[lengthEnd] & 0x80) != 0) {
        lengthEnd++;
      }
      corrupt[lengthEnd + 1] = 0;
      String corruptError =
          assertThrows(
                  IllegalArgumentException.class,
                  () ->
                      LanceScanner.scanPartialState(
                          allocator, uri, corrupt, columns, Optional.empty(), readOptions, options))
              .getMessage();
      assertTrue(corruptError.contains("failed to decode Protobuf"), corruptError);
      String rowOffsetError =
          assertThrows(
                  UnsupportedOperationException.class,
                  () ->
                      LanceScanner.scanPartialState(
                          allocator,
                          uri,
                          state,
                          List.of("_rowoffset"),
                          Optional.empty(),
                          readOptions,
                          options))
              .getMessage();
      assertTrue(rowOffsetError.contains("_rowoffset"), rowOffsetError);
      PartialScanOptions negative = new PartialScanOptions.Builder().batchSize(-1).build();
      assertThrows(
          IllegalArgumentException.class,
          () ->
              LanceScanner.scanPartialState(
                  allocator, uri, state, columns, Optional.empty(), readOptions, negative));
    }
  }

  @Test
  void testIndexLimitsAcrossPlanners(@TempDir Path tempDir) throws Exception {
    SplitOptions.Builder builder =
        SplitOptions.builder()
            .maxRows(Long.MAX_VALUE)
            .maxBytes(Long.MAX_VALUE)
            .indexedMaxFragments(Long.MAX_VALUE)
            .unindexedMaxFragments(Long.MAX_VALUE)
            .unindexedMaxRows(Long.MAX_VALUE)
            .unindexedMaxBytes(Long.MAX_VALUE);
    SplitOptions caps = builder.build();
    builder
        .indexedMaxFragments(3)
        .unindexedMaxFragments(1)
        .unindexedMaxRows(2)
        .unindexedMaxBytes(4);
    assertEquals(Optional.of(Long.MAX_VALUE), caps.getIndexedMaxFragments());
    assertEquals(Optional.of(Long.MAX_VALUE), caps.getUnindexedMaxFragments());
    assertEquals(Optional.of(Long.MAX_VALUE), caps.getUnindexedMaxRows());
    assertEquals(Optional.of(Long.MAX_VALUE), caps.getUnindexedMaxBytes());

    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, stableStorageWriteParams(false), 5, 3);
        LanceScanner rows = dataset.newScan(new ScanOptions.Builder().build());
        LanceScanner aggregate = dataset.newScan(TestUtils.aggregateScan("count").build());
        AggregateSplitPlan plan = aggregate.planAggregateSplits(caps)) {
      List<List<FragmentSlice>> splits = rows.planSplits(caps);
      assertEquals(1, splits.size());
      assertEquals(2, splits.get(0).size());
      assertEquals(splits, plan.getSplits());
      rows.close();
      aggregate.close();
      assertThrows(IllegalArgumentException.class, () -> rows.planSplits(caps));
      assertThrows(IllegalArgumentException.class, () -> aggregate.planAggregateSplits(caps));
    }
  }

  private static Stream<Arguments> invalidIndexLimits() {
    return Stream.of(
        Arguments.of(SplitOptions.builder().indexedMaxFragments(-1), "indexedMaxFragments=-1"),
        Arguments.of(SplitOptions.builder().unindexedMaxFragments(-1), "unindexedMaxFragments=-1"),
        Arguments.of(SplitOptions.builder().unindexedMaxRows(-1), "unindexedMaxRows=-1"),
        Arguments.of(SplitOptions.builder().unindexedMaxBytes(-1), "unindexedMaxBytes=-1"),
        Arguments.of(SplitOptions.builder().indexedMaxFragments(0), "indexed_max_fragments=0"),
        Arguments.of(SplitOptions.builder().unindexedMaxFragments(0), "unindexed_max_fragments=0"),
        Arguments.of(SplitOptions.builder().unindexedMaxRows(0), "unindexed_max_rows=0"),
        Arguments.of(SplitOptions.builder().unindexedMaxBytes(0), "unindexed_max_bytes=0"),
        Arguments.of(
            SplitOptions.builder().maxRows(8).unindexedMaxRows(9),
            "unindexed_max_rows=9 exceeding max_rows=8"),
        Arguments.of(
            SplitOptions.builder().maxBytes(8).unindexedMaxBytes(9),
            "unindexed_max_bytes=9 exceeding max_bytes=8"));
  }

  @ParameterizedTest(name = "{1}")
  @MethodSource("invalidIndexLimits")
  void rejectInvalidIndexLimitsOnEmptyDataset(
      SplitOptions.Builder builder, String message, @TempDir Path tempDir) throws Exception {
    SplitOptions caps = builder.build();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            new TestUtils.SimpleTestDataset(allocator, tempDir.toString()).createEmptyDataset();
        LanceScanner rows = dataset.newScan(new ScanOptions.Builder().build());
        LanceScanner aggregate = dataset.newScan(TestUtils.aggregateScan("count").build())) {
      String readError =
          assertThrows(IllegalArgumentException.class, () -> rows.planSplits(caps)).getMessage();
      String aggregateError =
          assertThrows(IllegalArgumentException.class, () -> aggregate.planAggregateSplits(caps))
              .getMessage();
      assertTrue(readError.contains(message), readError);
      assertTrue(aggregateError.contains(message), aggregateError);
    }
  }

  @Test
  void testPlanSplitsRejectsInvalidCapsAndRefusedScans(@TempDir Path tempDir) throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, stableStorageWriteParams(false), 5)) {
      SplitOptions noCaps = SplitOptions.builder().build();
      SplitOptions zero = SplitOptions.builder().maxRows(0).build();
      SplitOptions negative = SplitOptions.builder().maxRows(-1).build();
      try (LanceScanner scanner = dataset.newScan(new ScanOptions.Builder().build())) {
        String zeroError =
            assertThrows(IllegalArgumentException.class, () -> scanner.planSplits(zero))
                .getMessage();
        assertTrue(zeroError.contains("max_rows=0"), zeroError);
        String negativeError =
            assertThrows(IllegalArgumentException.class, () -> scanner.planSplits(negative))
                .getMessage();
        assertTrue(negativeError.contains("maxRows=-1"), negativeError);
        scanner.close();
        assertThrows(IllegalArgumentException.class, () -> scanner.planSplits(noCaps));
      }

      FragmentSlice slice = new FragmentSlice(dataset.getFragments().get(0).getId(), 0, 2);
      Map<String, ScanOptions> refused =
          ImmutableMap.of(
              "limit",
              new ScanOptions.Builder().limit(2).build(),
              "fragment_slices",
              new ScanOptions.Builder().fragmentSlices(Collections.singletonList(slice)).build());
      for (Map.Entry<String, ScanOptions> option : refused.entrySet()) {
        try (LanceScanner refusedScanner = dataset.newScan(option.getValue())) {
          String error =
              assertThrows(
                      UnsupportedOperationException.class, () -> refusedScanner.planSplits(noCaps))
                  .getMessage();
          assertTrue(error.contains(option.getKey()), error);
        }
      }
    }
  }

  @Test
  void testPlannedSplitsKeepHighBitFragmentIds(@TempDir Path tempDir) throws Exception {
    try (BufferAllocator allocator = new RootAllocator()) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, tempDir.toString());
      // Reserving IDs puts the second fragment at 2^31, which Java sees as a negative int.
      try (Dataset empty = testDataset.createEmptyDataset();
          Dataset first = testDataset.write(empty.version(), 5);
          Transaction reserve =
              new Transaction.Builder()
                  .readVersion(first.version())
                  .operation(ReserveFragments.builder().numFragments(Integer.MAX_VALUE).build())
                  .build();
          Dataset reserved = new CommitBuilder(first).execute(reserve);
          Dataset dataset = testDataset.write(reserved.version(), 5)) {
        int highBitId = dataset.candidateFragmentIds("id >= 0")[1];
        assertEquals(Integer.MIN_VALUE, highBitId);
        ScanOptions scan =
            new ScanOptions.Builder()
                .columns(Collections.singletonList("id"))
                .filter("id >= 0")
                .fragmentIds(Collections.singletonList(highBitId))
                .build();
        List<List<FragmentSlice>> splits;
        try (LanceScanner planner = dataset.newScan(scan)) {
          splits = planner.planSplits(SplitOptions.builder().maxRows(3).build());
        }
        assertEquals(
            Arrays.asList(
                Collections.singletonList(new FragmentSlice(highBitId, 0, 3)),
                Collections.singletonList(new FragmentSlice(highBitId, 3, 2))),
            splits);

        ScanOptions aggregate =
            TestUtils.aggregateScan("count").fragmentIds(List.of(highBitId)).build();
        try (LanceScanner scanner = dataset.newScan(aggregate);
            AggregateSplitPlan plan =
                scanner.planAggregateSplits(SplitOptions.builder().maxRows(3).build())) {
          assertEquals(splits, plan.getSplits());
          assertThrows(UnsupportedOperationException.class, () -> plan.getSplits().clear());
          assertThrows(UnsupportedOperationException.class, () -> plan.getSplits().get(0).clear());
          try (ArrowReader result = plan.merge(scanner.executeAggregateSplit(splits.get(0)))) {
            assertTrue(result.loadNextBatch());
            assertEquals(3L, result.getVectorSchemaRoot().getVector(0).getObject(0));
            assertFalse(result.loadNextBatch());
          }
        }

        List<Integer> ids = new ArrayList<>();
        for (List<FragmentSlice> split : splits) {
          ScanOptions task = new ScanOptions.Builder(scan).fragmentSlices(split).build();
          try (LanceScanner worker = dataset.newScan(task)) {
            ids.addAll(readIds(worker));
          }
        }
        assertEquals(Arrays.asList(0, 1, 2, 3, 4), ids);
      }
    }
  }

  @Test
  void testAggregateSplitValidation(@TempDir Path tempDir) throws Exception {
    SplitOptions caps = SplitOptions.builder().build();
    List<FragmentSlice> split = List.of(new FragmentSlice(0, 0, 1));
    ScanOptions scan = TestUtils.aggregateScan("count").build();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, stableStorageWriteParams(false), 5, 3);
        LanceScanner rows = dataset.newScan(new ScanOptions.Builder().build());
        LanceScanner scanner = dataset.newScan(scan)) {
      assertThrows(IllegalArgumentException.class, () -> rows.planAggregateSplits(caps));
      assertThrows(IllegalArgumentException.class, () -> rows.executeAggregateSplit(split));
      assertThrows(UnsupportedOperationException.class, () -> scanner.planSplits(caps));
      assertThrows(
          IllegalArgumentException.class,
          () -> scanner.planAggregateSplits(SplitOptions.builder().maxRows(0).build()));
      assertThrows(
          IllegalArgumentException.class,
          () -> scanner.planAggregateSplits(SplitOptions.builder().maxBytes(-1).build()));
      assertThrows(
          IllegalArgumentException.class,
          () -> scanner.executeAggregateSplit(Collections.singletonList(null)));
      assertThrows(
          IllegalArgumentException.class,
          () -> scanner.executeAggregateSplit(List.of(new FragmentSlice(99, 0, 1))));
      try (AggregateSplitPlan plan =
          scanner.planAggregateSplits(SplitOptions.builder().maxBytes(1).maxRows(2).build())) {
        assertEquals(8, plan.getSplits().size());
      }
      ByteBuffer noRelations = ByteBuffer.allocateDirect(2).put(new byte[] {0x78, 0x01}).flip();
      assertThrows(
          IllegalArgumentException.class,
          () -> dataset.newScan(new ScanOptions.Builder().substraitAggregate(noRelations).build()));
      ColumnOrdering.Builder order = new ColumnOrdering.Builder();
      order.setColumnName("id");
      for (ScanOptions refused :
          List.of(
              new ScanOptions.Builder(scan).limit(1).build(),
              new ScanOptions.Builder(scan).setColumnOrderings(List.of(order.build())).build(),
              new ScanOptions.Builder(scan)
                  .physicalRowAddresses(LanceScanner.serializeRowAddresses(new long[] {0}))
                  .build(),
              new ScanOptions.Builder(scan).fragmentSlices(split).build())) {
        try (LanceScanner invalid = dataset.newScan(refused)) {
          assertThrows(
              UnsupportedOperationException.class, () -> invalid.planAggregateSplits(caps));
          assertThrows(
              UnsupportedOperationException.class, () -> invalid.executeAggregateSplit(split));
        }
      }
      scanner.close();
      assertThrows(IllegalArgumentException.class, () -> scanner.planAggregateSplits(caps));
      assertThrows(IllegalArgumentException.class, () -> scanner.executeAggregateSplit(split));
    }
  }

  private static WriteParams stableStorageWriteParams(boolean enableStableRowIds) {
    return new WriteParams.Builder()
        .withDataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_STABLE)
        .withEnableStableRowIds(enableStableRowIds)
        .build();
  }

  private static Dataset createDataset(
      BufferAllocator allocator,
      Path datasetPath,
      WriteParams writeParams,
      int... fragmentRowCounts)
      throws Exception {
    String path = datasetPath.toString();
    TestUtils.SimpleTestDataset testDataset = new TestUtils.SimpleTestDataset(allocator, path);
    testDataset.createDatasetWithWriteParams(writeParams).close();
    List<FragmentMetadata> metadata = new ArrayList<>();
    for (int rowCount : fragmentRowCounts) {
      metadata.addAll(testDataset.createNewFragment(rowCount, writeParams));
    }
    return Dataset.commit(allocator, path, new FragmentOperation.Append(metadata), Optional.of(1L));
  }

  private static List<Integer> readIds(Scanner scanner) throws IOException {
    List<Integer> ids = new ArrayList<>();
    try (ArrowReader reader = scanner.scanBatches()) {
      VectorSchemaRoot root = reader.getVectorSchemaRoot();
      while (reader.loadNextBatch()) {
        IntVector vector = (IntVector) root.getVector("id");
        for (int index = 0; index < root.getRowCount(); index++) {
          ids.add(vector.get(index));
        }
      }
    }
    return ids;
  }
}
