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
import org.lance.Fragment;
import org.lance.FragmentMetadata;
import org.lance.FragmentOperation;
import org.lance.LanceConstants;
import org.lance.TestUtils;
import org.lance.TestVectorDataset;
import org.lance.WriteParams;

import org.apache.arrow.dataset.scanner.Scanner;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LanceScannerPhysicalRowAddrTest {

  private static long rowAddr(int fragmentId, int rowOffset) {
    return (Integer.toUnsignedLong(fragmentId) << 32) | Integer.toUnsignedLong(rowOffset);
  }

  @Test
  void testScanOptionsValidationAndCopy() {
    byte[] serialized =
        LanceScanner.serializeRowAddresses(new long[] {rowAddr(0, 1), rowAddr(1, 2)});
    ScanOptions options = new ScanOptions.Builder().physicalRowAddresses(serialized).build();

    byte[] returned = options.getPhysicalRowAddresses().orElseThrow();
    assertArrayEquals(serialized, returned);
    assertNotSame(serialized, returned);

    // Mutating caller or returned byte arrays must not affect options.
    serialized[0] ^= 0xFF;
    returned[0] ^= 0xFF;
    assertArrayEquals(
        LanceScanner.serializeRowAddresses(new long[] {rowAddr(0, 1), rowAddr(1, 2)}),
        options.getPhysicalRowAddresses().orElseThrow());

    ScanOptions copied = new ScanOptions.Builder(options).build();
    assertArrayEquals(
        options.getPhysicalRowAddresses().orElseThrow(),
        copied.getPhysicalRowAddresses().orElseThrow());
    assertTrue(options.toString().contains("physicalRowAddresses"));

    assertThrows(
        NullPointerException.class, () -> new ScanOptions.Builder().physicalRowAddresses(null));
    assertThrows(NullPointerException.class, () -> LanceScanner.serializeRowAddresses(null));

    assertThrows(
        IllegalArgumentException.class,
        () ->
            new ScanOptions.Builder()
                .fragmentSlices(Collections.singletonList(new FragmentSlice(0, 0, 1)))
                .physicalRowAddresses(returned)
                .build());
  }

  @Test
  void testOverriddenPhysicalRowSelection(@TempDir Path tempDir) throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            createDataset(allocator, tempDir, stableStorageWriteParams(false), 3, 2)) {
      Fragment fragment = dataset.getFragments().get(1);
      ScanOptions options =
          new ScanOptions(
              Optional.empty(),
              Optional.empty(),
              Optional.of(List.of("id")),
              Optional.empty(),
              Optional.empty(),
              Optional.empty(),
              Optional.empty(),
              Optional.empty(),
              Optional.empty(),
              false,
              false,
              false,
              1,
              Optional.empty(),
              true,
              Optional.empty(),
              false) {
            @Override
            public Optional<byte[]> getPhysicalRowAddresses() {
              return Optional.of(
                  LanceScanner.serializeRowAddresses(new long[] {rowAddr(fragment.getId(), 1)}));
            }
          };
      try (LanceScanner scanner = dataset.newScan(options);
          LanceScanner copied = fragment.newScan(options);
          AsyncScanner async = AsyncScanner.create(dataset, options, allocator);
          ArrowReader reader = async.scanBatchesAsync().get(10, TimeUnit.SECONDS)) {
        assertEquals(List.of(1), readIds(scanner));
        assertEquals(List.of(1), readIds(copied));
        assertEquals(List.of(1), readIds(reader));
      }
    }
  }

  @Test
  void testLogicalRowIdMaskCopies() {
    byte[] allow = LanceScanner.serializeRowIds(new long[] {1, 3});
    byte[] block = LanceScanner.serializeRowIds(new long[] {3});
    ScanOptions options =
        new ScanOptions.Builder().rowIdAllowlist(allow).rowIdBlocklist(block).build();
    allow[0] ^= 1;
    block[0] ^= 1;
    options.getRowIdAllowlist().orElseThrow()[0] ^= 2;
    options.getRowIdBlocklist().orElseThrow()[0] ^= 2;

    ScanOptions copy = new ScanOptions.Builder(options).build();
    assertArrayEquals(
        LanceScanner.serializeRowIds(new long[] {1, 3}), copy.getRowIdAllowlist().orElseThrow());
    assertArrayEquals(
        LanceScanner.serializeRowIds(new long[] {3}), copy.getRowIdBlocklist().orElseThrow());
    assertThrows(NullPointerException.class, () -> new ScanOptions.Builder().rowIdAllowlist(null));
    assertThrows(NullPointerException.class, () -> new ScanOptions.Builder().rowIdBlocklist(null));
    assertThrows(NullPointerException.class, () -> LanceScanner.serializeRowIds(null));
  }

  @Test
  void testEmptyAndMalformedRowIdMasks(@TempDir Path tempDir) throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset =
            createDataset(allocator, tempDir, stableStorageWriteParams(false), 3, 2)) {
      byte[] empty = LanceScanner.serializeRowIds(new long[0]);
      try (LanceScanner allow =
              dataset.newScan(new ScanOptions.Builder().rowIdAllowlist(empty).build());
          LanceScanner block =
              dataset.newScan(new ScanOptions.Builder().rowIdBlocklist(empty).build())) {
        assertEquals(0L, allow.countRows());
        assertEquals(5L, block.countRows());
        assertEquals(List.of(), readIds(allow));
        assertEquals(List.of(0, 1, 2, 0, 1), readIds(block));
      }

      ScanOptions badAllow = new ScanOptions.Builder().rowIdAllowlist(new byte[0]).build();
      ScanOptions badBlock =
          new ScanOptions.Builder().rowIdAllowlist(empty).rowIdBlocklist(new byte[0]).build();
      assertTrue(
          assertThrows(IllegalArgumentException.class, () -> dataset.newScan(badAllow))
              .getMessage()
              .contains("allowlist"));
      assertTrue(
          assertThrows(IllegalArgumentException.class, () -> dataset.newScan(badBlock))
              .getMessage()
              .contains("blocklist"));
    }
  }

  @Test
  void testStableRowIdMaskIntersectsPhysicalAddresses(@TempDir Path tempDir) throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, stableStorageWriteParams(true), 5, 6)) {
      int first = dataset.getFragments().get(0).getId();
      int second = dataset.getFragments().get(1).getId();
      // Stable IDs 7 and 8 refer to offsets 2 and 3 in the second fragment.
      ScanOptions scan =
          new ScanOptions.Builder()
              .physicalRowAddresses(
                  LanceScanner.serializeRowAddresses(
                      new long[] {
                        rowAddr(first, 4),
                        rowAddr(second, 2),
                        rowAddr(second, 3),
                        rowAddr(second, 5)
                      }))
              .rowIdAllowlist(LanceScanner.serializeRowIds(new long[] {1, 4, 7, 8}))
              .rowIdBlocklist(LanceScanner.serializeRowIds(new long[] {8}))
              .columns(List.of("id"))
              .build();
      try (LanceScanner scanner = dataset.newScan(scan);
          AsyncScanner async = AsyncScanner.create(dataset, scan, allocator);
          ArrowReader reader = async.scanBatchesAsync().get(10, TimeUnit.SECONDS)) {
        assertEquals(List.of(4, 2), readIds(scanner));
        assertEquals(List.of(4, 2), readIds(reader));
      }
    }
  }

  @Test
  void testSparseAndDenseAddressSetsAcrossFragments(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(true);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 5, 6)) {
      assertTrue(dataset.hasStableRowIds());
      List<Fragment> fragments = dataset.getFragments();
      int firstFragmentId = fragments.get(0).getId();
      int secondFragmentId = fragments.get(1).getId();

      // Sparse selection across two fragments.
      byte[] sparse =
          LanceScanner.serializeRowAddresses(
              new long[] {
                rowAddr(firstFragmentId, 0),
                rowAddr(firstFragmentId, 4),
                rowAddr(secondFragmentId, 1),
                rowAddr(secondFragmentId, 5)
              });
      ScanOptions sparseOptions =
          new ScanOptions.Builder()
              .physicalRowAddresses(sparse)
              .columns(Collections.singletonList("id"))
              .build();
      try (LanceScanner scanner = dataset.newScan(sparseOptions)) {
        assertEquals(Arrays.asList(0, 4, 1, 5), readIds(scanner));
      }

      // Dense contiguous range across both fragments.
      byte[] dense =
          LanceScanner.serializeRowAddresses(
              new long[] {
                rowAddr(firstFragmentId, 2),
                rowAddr(firstFragmentId, 3),
                rowAddr(firstFragmentId, 4),
                rowAddr(secondFragmentId, 0),
                rowAddr(secondFragmentId, 1),
                rowAddr(secondFragmentId, 2)
              });
      ScanOptions denseOptions =
          new ScanOptions.Builder()
              .physicalRowAddresses(dense)
              .columns(Collections.singletonList("id"))
              .build();
      try (LanceScanner scanner = dataset.newScan(denseOptions)) {
        assertEquals(Arrays.asList(2, 3, 4, 0, 1, 2), readIds(scanner));
      }
    }
  }

  @Test
  void testDeletedRowsAreExcluded(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(true);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 6)) {
      int fragmentId = dataset.getFragments().get(0).getId();
      dataset.delete("id = 2 OR id = 4");

      byte[] addrs =
          LanceScanner.serializeRowAddresses(
              new long[] {
                rowAddr(fragmentId, 1),
                rowAddr(fragmentId, 2),
                rowAddr(fragmentId, 3),
                rowAddr(fragmentId, 4),
                rowAddr(fragmentId, 5)
              });
      ScanOptions options =
          new ScanOptions.Builder()
              .physicalRowAddresses(addrs)
              .columns(Collections.singletonList("id"))
              .build();
      try (LanceScanner scanner = dataset.newScan(options)) {
        assertEquals(Arrays.asList(1, 3, 5), readIds(scanner));
      }
    }
  }

  @Test
  void testFragmentIdsAndFragmentNewScanIntersection(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(false);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 5, 6)) {
      List<Fragment> fragments = dataset.getFragments();
      int firstFragmentId = fragments.get(0).getId();
      int secondFragmentId = fragments.get(1).getId();

      byte[] addrs =
          LanceScanner.serializeRowAddresses(
              new long[] {
                rowAddr(firstFragmentId, 1),
                rowAddr(firstFragmentId, 3),
                rowAddr(secondFragmentId, 2),
                rowAddr(secondFragmentId, 4)
              });

      ScanOptions secondFragOnly =
          new ScanOptions.Builder()
              .physicalRowAddresses(addrs)
              .fragmentIds(Collections.singletonList(secondFragmentId))
              .columns(Collections.singletonList("id"))
              .build();
      try (LanceScanner scanner = dataset.newScan(secondFragOnly)) {
        assertEquals(Arrays.asList(2, 4), readIds(scanner));
      }

      ScanOptions noFragmentScope =
          new ScanOptions.Builder()
              .physicalRowAddresses(addrs)
              .columns(Collections.singletonList("id"))
              .build();
      try (LanceScanner scanner = fragments.get(0).newScan(noFragmentScope)) {
        assertEquals(Arrays.asList(1, 3), readIds(scanner));
      }
    }
  }

  @Test
  void testCombinedWithFilterAndProjection(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(false);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 8)) {
      int fragmentId = dataset.getFragments().get(0).getId();
      byte[] addrs =
          LanceScanner.serializeRowAddresses(
              new long[] {
                rowAddr(fragmentId, 1),
                rowAddr(fragmentId, 2),
                rowAddr(fragmentId, 5),
                rowAddr(fragmentId, 7)
              });
      ScanOptions options =
          new ScanOptions.Builder()
              .physicalRowAddresses(addrs)
              .columns(Collections.singletonList("id"))
              .filter("id >= 2 AND id <= 6")
              .build();
      try (LanceScanner scanner = dataset.newScan(options);
          ArrowReader reader = scanner.scanBatches()) {
        List<Integer> ids = new ArrayList<>();
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        assertEquals(1, root.getSchema().getFields().size());
        assertEquals("id", root.getSchema().getFields().get(0).getName());
        while (reader.loadNextBatch()) {
          IntVector vector = (IntVector) root.getVector("id");
          for (int i = 0; i < root.getRowCount(); i++) {
            ids.add(vector.get(i));
          }
        }
        assertEquals(Arrays.asList(2, 5), ids);
      }
    }
  }

  @Test
  void testEmptyAddressSetReturnsZeroRows(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(false);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 5)) {
      byte[] empty = LanceScanner.serializeRowAddresses(new long[0]);
      ScanOptions options =
          new ScanOptions.Builder()
              .physicalRowAddresses(empty)
              .columns(Collections.singletonList("id"))
              .build();
      try (LanceScanner scanner = dataset.newScan(options)) {
        assertEquals(Collections.emptyList(), readIds(scanner));
      }
    }
  }

  @Test
  void testInvalidSerializedBytesRejected(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(false);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 3)) {
      ScanOptions invalid =
          new ScanOptions.Builder().physicalRowAddresses(new byte[] {1, 2}).build();
      IllegalArgumentException err =
          assertThrows(IllegalArgumentException.class, () -> dataset.newScan(invalid));
      assertTrue(err.getMessage().contains("physicalRowAddresses"), err.getMessage());
    }
  }

  @Test
  void testRejectedOnLegacyStorageAndSearchQueries(@TempDir Path tempDir) throws Exception {
    Path legacyDir = tempDir.resolve("legacy");
    WriteParams legacyParams =
        new WriteParams.Builder()
            .withDataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_LEGACY)
            .build();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset legacy = createDataset(allocator, legacyDir, legacyParams, 4)) {
      int fragId = legacy.getFragments().get(0).getId();
      byte[] addrs = LanceScanner.serializeRowAddresses(new long[] {rowAddr(fragId, 0)});
      try (LanceScanner scanner =
          legacy.newScan(new ScanOptions.Builder().physicalRowAddresses(addrs).build())) {
        UnsupportedOperationException err =
            assertThrows(UnsupportedOperationException.class, scanner::scanBatches);
        assertTrue(err.getMessage().contains("legacy-storage"), err.getMessage());
      }
    }

    Path v2Dir = tempDir.resolve("v2");
    try (TestVectorDataset vectorFixture = new TestVectorDataset(v2Dir);
        Dataset dataset = vectorFixture.create()) {
      int fragId = dataset.getFragments().get(0).getId();
      byte[] addrs = LanceScanner.serializeRowAddresses(new long[] {rowAddr(fragId, 0)});

      Query vectorQuery =
          new Query.Builder()
              .setColumn(TestVectorDataset.vectorColumnName)
              .setKey(new float[32])
              .setK(2)
              .build();
      try (LanceScanner scanner =
          dataset.newScan(
              new ScanOptions.Builder().physicalRowAddresses(addrs).nearest(vectorQuery).build())) {
        UnsupportedOperationException err =
            assertThrows(UnsupportedOperationException.class, scanner::scanBatches);
        assertTrue(err.getMessage().contains("with_physical_row_addr_prefilter"), err.getMessage());
      }

      try (LanceScanner scanner =
          dataset.newScan(
              new ScanOptions.Builder()
                  .physicalRowAddresses(addrs)
                  .fullTextQuery(FullTextQuery.match("s-0", "s"))
                  .build())) {
        UnsupportedOperationException err =
            assertThrows(UnsupportedOperationException.class, scanner::scanBatches);
        assertTrue(err.getMessage().contains("with_physical_row_addr_prefilter"), err.getMessage());
      }
    }
  }

  @Test
  void testAsyncScannerSupportsPhysicalRowAddresses(@TempDir Path tempDir) throws Exception {
    WriteParams writeParams = stableStorageWriteParams(false);
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator, tempDir, writeParams, 5, 6)) {
      List<Fragment> fragments = dataset.getFragments();
      int firstFragmentId = fragments.get(0).getId();
      int secondFragmentId = fragments.get(1).getId();
      byte[] addrs =
          LanceScanner.serializeRowAddresses(
              new long[] {rowAddr(firstFragmentId, 3), rowAddr(secondFragmentId, 2)});
      ScanOptions options =
          new ScanOptions.Builder()
              .physicalRowAddresses(addrs)
              .columns(Collections.singletonList("id"))
              .build();
      try (AsyncScanner scanner = AsyncScanner.create(dataset, options, allocator);
          ArrowReader reader = scanner.scanBatchesAsync().get(10, TimeUnit.SECONDS)) {
        assertEquals(Arrays.asList(3, 2), readIds(reader));
      }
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
    try (ArrowReader reader = scanner.scanBatches()) {
      return readIds(reader);
    }
  }

  private static List<Integer> readIds(ArrowReader reader) throws IOException {
    List<Integer> ids = new ArrayList<>();
    VectorSchemaRoot root = reader.getVectorSchemaRoot();
    while (reader.loadNextBatch()) {
      IntVector vector = (IntVector) root.getVector("id");
      for (int index = 0; index < root.getRowCount(); index++) {
        ids.add(vector.get(index));
      }
    }
    return ids;
  }
}
