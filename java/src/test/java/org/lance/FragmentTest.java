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

import org.lance.file.FileWriteOptions;
import org.lance.fragment.DeletionFile;
import org.lance.fragment.DeletionFileType;
import org.lance.fragment.FragmentMergeResult;
import org.lance.fragment.FragmentUpdateResult;
import org.lance.fragment.OverlayWriter;
import org.lance.ipc.LanceScanner;
import org.lance.ipc.ScanOptions;
import org.lance.operation.DataOverlay;
import org.lance.operation.Merge;
import org.lance.operation.Project;
import org.lance.operation.ReserveFragments;
import org.lance.operation.Update;
import org.lance.schema.LanceField;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.DecimalVector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.UInt8Vector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class FragmentTest {
  @Test
  void testDeletionFileRelativePath() {
    DeletionFile bitmap = new DeletionFile(7, 11, 2L, DeletionFileType.BITMAP, null);
    DeletionFile array = new DeletionFile(7, 11, 2L, DeletionFileType.ARRAY, null);
    DeletionFile highBitId = new DeletionFile(-1L, 11, 2L, DeletionFileType.BITMAP, null);
    byte[] inlineBytes = new byte[] {1, 2, 3};
    DeletionFile inline = new DeletionFile(7, 11, 2L, DeletionFileType.BITMAP, null, inlineBytes);

    assertEquals("_deletions/5-11-7.bin", bitmap.getRelativePath(5));
    assertEquals("_deletions/5-11-7.arrow", array.getRelativePath(5));
    assertEquals("_deletions/5-11-18446744073709551615.bin", highBitId.getRelativePath(5));
    assertArrayEquals(inlineBytes, inline.getInline());
    assertNull(inline.getRelativePath(5));
    assertThrows(IllegalArgumentException.class, () -> bitmap.getRelativePath(-1));

    String explicitPath = "_deletions/0b2f8a3c-6d4e-4f10-9a7b-1c2d3e4f5a6b.bin";
    DeletionFile explicit =
        new DeletionFile(7, 11, 2L, DeletionFileType.BITMAP, null, null, explicitPath);
    assertEquals(explicitPath, explicit.getRelativePath(5));
    assertEquals(explicitPath, explicit.getRelativePath(99));
    assertEquals(Optional.of(explicitPath), explicit.getPath());
    assertEquals(Optional.empty(), bitmap.getPath());
    assertThrows(
        IllegalArgumentException.class,
        () ->
            new DeletionFile(7, 11, 2L, DeletionFileType.BITMAP, null, inlineBytes, explicitPath));
  }

  @Test
  void testExplicitDeletionPathRoundTrip(@TempDir Path tempDir) throws Exception {
    Path datasetDir = tempDir.resolve("explicit_deletion_round_trip");
    String datasetPath = datasetDir.toString();
    String explicitRelPath = "_deletions/0b2f8a3c-6d4e-4f10-9a7b-1c2d3e4f5a6b.arrow";

    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      try (Dataset dataset = testDataset.write(1, 5)) {
        dataset.delete("id = 1");
        assertEquals(4, dataset.countRows());

        FragmentMetadata derivedMeta = dataset.getFragments().get(0).metadata();
        DeletionFile derivedDel = derivedMeta.getDeletionFile();
        assertNotNull(derivedDel);
        assertEquals(Optional.empty(), derivedDel.getPath());
        String derivedRelPath = derivedDel.getRelativePath(derivedMeta.getId());
        assertNotNull(derivedRelPath);

        Files.move(datasetDir.resolve(derivedRelPath), datasetDir.resolve(explicitRelPath));

        DeletionFile explicitDel =
            new DeletionFile(
                derivedDel.getId(),
                derivedDel.getReadVersion(),
                derivedDel.getNumDeletedRows(),
                derivedDel.getFileType(),
                derivedDel.getBaseId().orElse(null),
                null,
                explicitRelPath);
        FragmentMetadata withExplicit =
            new FragmentMetadata(
                derivedMeta.getId(),
                derivedMeta.getFiles(),
                derivedMeta.getPhysicalRows(),
                explicitDel,
                derivedMeta.getRowIdMeta(),
                derivedMeta.getCreatedAtVersionMeta(),
                derivedMeta.getLastUpdatedAtVersionMeta(),
                derivedMeta.getReferencedLanceFiles(),
                derivedMeta.getClusteringId(),
                derivedMeta.getMetadata());

        Update setExplicit =
            Update.builder()
                .updatedFragments(Collections.singletonList(withExplicit))
                .updateMode(Optional.of(Update.UpdateMode.RewriteRows))
                .build();
        try (Transaction tx1 =
                new Transaction.Builder()
                    .readVersion(dataset.version())
                    .operation(setExplicit)
                    .build();
            Dataset v3 = new CommitBuilder(dataset).execute(tx1)) {
          FragmentMetadata v3Meta = v3.getFragments().get(0).metadata();
          DeletionFile v3Del = v3Meta.getDeletionFile();
          assertNotNull(v3Del);
          assertEquals(Optional.of(explicitRelPath), v3Del.getPath());
          assertEquals(explicitRelPath, v3Del.getRelativePath(v3Meta.getId()));
          assertEquals(explicitRelPath, v3Del.getRelativePath(99));

          Update roundTrip =
              Update.builder()
                  .updatedFragments(Collections.singletonList(v3Meta))
                  .updateMode(Optional.of(Update.UpdateMode.RewriteRows))
                  .build();
          try (Transaction tx2 =
                  new Transaction.Builder().readVersion(v3.version()).operation(roundTrip).build();
              Dataset v4 = new CommitBuilder(v3).execute(tx2)) {
            FragmentMetadata v4Meta = v4.getFragments().get(0).metadata();
            assertEquals(Optional.of(explicitRelPath), v4Meta.getDeletionFile().getPath());
            assertEquals(4, v4.countRows());
            assertEquals(0, v4.countRows("id = 1"));
          }
        }
      }
    }

    try (Dataset reopened = Dataset.open(datasetPath)) {
      FragmentMetadata reopenedMeta = reopened.getFragments().get(0).metadata();
      assertEquals(Optional.of(explicitRelPath), reopenedMeta.getDeletionFile().getPath());
      assertEquals(4, reopened.countRows());
      assertEquals(0, reopened.countRows("id = 1"));
    }
  }

  @Test
  void testInlineDeletionFileRoundTrip(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("inline_deletion_round_trip").toString();
    byte[] expectedInline;
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      try (Dataset dataset = testDataset.write(1, 5)) {
        dataset.updateConfig(Map.of("lance.deletions.inline_max_bytes", "4096"));
        dataset.delete("id = 1");
        assertEquals(4, dataset.countRows());

        FragmentMetadata original = dataset.getFragments().get(0).metadata();
        DeletionFile deletionFile = original.getDeletionFile();
        assertNotNull(deletionFile);
        assertNull(deletionFile.getRelativePath(original.getId()));
        expectedInline = deletionFile.getInline();
        assertNotNull(expectedInline);
        assertTrue(expectedInline.length > 0);

        Update update =
            Update.builder()
                .updatedFragments(Collections.singletonList(original))
                .updateMode(Optional.of(Update.UpdateMode.RewriteRows))
                .build();
        try (Transaction transaction =
                new Transaction.Builder().readVersion(dataset.version()).operation(update).build();
            Dataset committed = new CommitBuilder(dataset).execute(transaction)) {
          assertArrayEquals(
              expectedInline,
              committed.getFragments().get(0).metadata().getDeletionFile().getInline());
        }
      }
    }

    try (Dataset reopened = Dataset.open(datasetPath)) {
      assertEquals(4, reopened.countRows());
      assertEquals(0, reopened.countRows("id = 1"));
      assertArrayEquals(
          expectedInline, reopened.getFragments().get(0).metadata().getDeletionFile().getInline());
    }
  }

  @Test
  void testFragmentCreateFfiArray(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("new_fragment_array").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      testDataset.createNewFragment(20);
    }
  }

  @Test
  void testFragmentWriteRejectsZeroMaxPageBytes(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("zero_max_page_bytes").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      WriteParams params =
          new WriteParams.Builder()
              .withFileWriteOptions(FileWriteOptions.builder().maxPageBytes(0).build())
              .build();

      IllegalArgumentException error =
          assertThrows(
              IllegalArgumentException.class, () -> testDataset.createNewFragment(3, params));
      assertTrue(error.getMessage().contains("max_page_bytes must be greater than 0, got 0"));
    }
  }

  @Test
  void testFragmentCreate(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("new_fragment").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      int rowCount = 21;
      FragmentMetadata fragmentMeta = testDataset.createNewFragment(rowCount);
      assertEquals(fragmentMeta.getFiles(), fragmentMeta.getReferencedLanceFiles());

      // Commit fragment
      FragmentOperation.Append appendOp = new FragmentOperation.Append(Arrays.asList(fragmentMeta));
      try (Dataset dataset = Dataset.commit(allocator, datasetPath, appendOp, Optional.of(1L))) {
        assertEquals(2, dataset.version());
        assertEquals(2, dataset.latestVersion());
        assertEquals(rowCount, dataset.countRows());
        Fragment fragment = dataset.getFragments().get(0);

        try (LanceScanner scanner = fragment.newScan()) {
          Schema schemaRes = scanner.schema();
          assertEquals(testDataset.getSchema(), schemaRes);
        }
      }
    }
  }

  @Test
  void testWriteFragmentWithSchemaOverride(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("fragment_schema_override").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        List<org.apache.arrow.vector.types.pojo.Field> fieldList =
            new ArrayList<>(testDataset.getSchema().getFields());
        Collections.reverse(fieldList);

        try (Transaction projectTxn =
                new Transaction.Builder()
                    .readVersion(dataset.version())
                    .operation(Project.builder().schema(new Schema(fieldList)).build())
                    .build();
            Dataset evolvedDataset = new CommitBuilder(dataset).execute(projectTxn);
            VectorSchemaRoot root =
                VectorSchemaRoot.create(evolvedDataset.getSchema(), allocator)) {
          root.allocateNew();
          VarCharVector nameVector = (VarCharVector) root.getVector("name");
          IntVector idVector = (IntVector) root.getVector("id");
          nameVector.setSafe(0, "Person 1".getBytes(StandardCharsets.UTF_8));
          idVector.setSafe(0, 1);
          root.setRowCount(1);

          List<FragmentMetadata> fragments =
              Fragment.write()
                  .datasetUri(datasetPath)
                  .allocator(allocator)
                  .data(root)
                  .schema(evolvedDataset.getLanceSchema())
                  .mode(WriteParams.WriteMode.APPEND)
                  .execute();

          assertEquals(1, fragments.size());
          assertEquals(1, fragments.get(0).getPhysicalRows());
          assertArrayEquals(
              evolvedDataset.getLanceSchema().fields().stream()
                  .mapToInt(LanceField::getId)
                  .toArray(),
              fragments.get(0).getFiles().get(0).getFields());

          FragmentOperation.Append appendOp = new FragmentOperation.Append(fragments);
          try (Dataset appendedDataset =
                  Dataset.commit(
                      allocator, datasetPath, appendOp, Optional.of(evolvedDataset.version()));
              ArrowReader reader = appendedDataset.newScan().scanBatches()) {
            assertEquals(3, appendedDataset.version());
            assertEquals(1, appendedDataset.countRows());
            assertTrue(reader.loadNextBatch());
            VectorSchemaRoot batch = reader.getVectorSchemaRoot();
            assertEquals(1, batch.getRowCount());
            assertEquals(
                "Person 1",
                new String(
                    ((VarCharVector) batch.getVector("name")).get(0), StandardCharsets.UTF_8));
            assertEquals(1, ((IntVector) batch.getVector("id")).get(0));
          }
          for (String version : new String[] {"not-a-version", null}) {
            long base = allocator.getAllocatedMemory();
            try (ArrowStreamReader sr = newColumnStream(allocator, 1, 1);
                ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
              Data.exportArrayStream(allocator, sr, stream);
              WriteFragmentBuilder wb =
                  Fragment.write()
                      .datasetUri(datasetPath)
                      .allocator(allocator)
                      .data(stream)
                      .schema(evolvedDataset.getLanceSchema());
              if (version != null) wb.dataStorageVersion(version);
              try {
                assertThrows(RuntimeException.class, wb::execute);
              } finally {
                if (stream.snapshot().release != 0) stream.release();
              }
            }
            assertEquals(base, allocator.getAllocatedMemory());
          }
        }
      }
    }
  }

  @Test
  void testWriteFragmentWithSession(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("fragment_with_session").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Session session = Session.builder().build()) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();

      long sizeBefore = session.sizeBytes();
      try (VectorSchemaRoot root = VectorSchemaRoot.create(testDataset.getSchema(), allocator)) {
        root.allocateNew();
        VarCharVector nameVector = (VarCharVector) root.getVector("name");
        IntVector idVector = (IntVector) root.getVector("id");
        nameVector.setSafe(0, "Person 1".getBytes(StandardCharsets.UTF_8));
        idVector.setSafe(0, 1);
        root.setRowCount(1);

        // First append in APPEND mode without an explicit schema: the
        // manifest load for schema inference populates the shared session's
        // metadata cache.
        List<FragmentMetadata> firstFragments =
            appendWithSession(datasetPath, allocator, root, session);
        assertEquals(1, firstFragments.size());
        assertEquals(1, firstFragments.get(0).getPhysicalRows());
        assertTrue(session.sizeBytes() > sizeBefore);
        long hitsAfterFirst = session.metadataCacheStats().getHits();

        // Second append through the same session: schema inference reads the
        // manifest cached by the first write, so cache hits must increase.
        List<FragmentMetadata> secondFragments =
            appendWithSession(datasetPath, allocator, root, session);
        assertEquals(1, secondFragments.size());
        assertEquals(1, secondFragments.get(0).getPhysicalRows());
        assertTrue(session.metadataCacheStats().getHits() > hitsAfterFirst);

        // A closed session has a zero native handle and degrades to "no
        // session", matching Dataset's behavior for closed sessions.
        Session closedSession = Session.builder().build();
        closedSession.close();
        List<FragmentMetadata> fragmentsWithClosedSession =
            appendWithSession(datasetPath, allocator, root, closedSession);
        assertEquals(1, fragmentsWithClosedSession.size());
      }
    }
  }

  private static List<FragmentMetadata> appendWithSession(
      String datasetPath, RootAllocator allocator, VectorSchemaRoot root, Session session) {
    return Fragment.write()
        .datasetUri(datasetPath)
        .allocator(allocator)
        .data(root)
        .mode(WriteParams.WriteMode.APPEND)
        .session(session)
        .execute();
  }

  @Test
  void commitWithoutVersion(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("commit_without_version").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      FragmentMetadata meta = testDataset.createNewFragment(20);
      FragmentOperation.Append appendOp = new FragmentOperation.Append(Arrays.asList(meta));
      assertThrows(
          IllegalArgumentException.class,
          () -> {
            Dataset.commit(allocator, datasetPath, appendOp, Optional.empty());
          });
    }
  }

  @Test
  void appendWithoutFragment(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("append_without_fragment").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      assertThrows(
          IllegalArgumentException.class,
          () -> {
            new FragmentOperation.Append(new ArrayList<>());
          });
    }
  }

  @Test
  void testOverwriteCommit(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("testOverwriteCommit").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();

      // Commit fragment
      int rowCount = 20;
      FragmentMetadata fragmentMeta = testDataset.createNewFragment(rowCount);
      FragmentOperation.Overwrite overwrite =
          new FragmentOperation.Overwrite(
              Collections.singletonList(fragmentMeta), testDataset.getSchema());
      try (Dataset dataset = Dataset.commit(allocator, datasetPath, overwrite, Optional.of(1L))) {
        assertEquals(2, dataset.version());
        assertEquals(2, dataset.latestVersion());
        assertEquals(rowCount, dataset.countRows());
        Fragment fragment = dataset.getFragments().get(0);

        try (LanceScanner scanner = fragment.newScan()) {
          Schema schemaRes = scanner.schema();
          assertEquals(testDataset.getSchema(), schemaRes);
        }
      }

      // Commit fragment again
      rowCount = 40;
      fragmentMeta = testDataset.createNewFragment(rowCount);
      overwrite =
          new FragmentOperation.Overwrite(
              Collections.singletonList(fragmentMeta), testDataset.getSchema());
      try (Dataset dataset = Dataset.commit(allocator, datasetPath, overwrite, Optional.of(2L))) {
        assertEquals(3, dataset.version());
        assertEquals(3, dataset.latestVersion());
        assertEquals(rowCount, dataset.countRows());
        Fragment fragment = dataset.getFragments().get(0);

        try (LanceScanner scanner = fragment.newScan()) {
          Schema schemaRes = scanner.schema();
          assertEquals(testDataset.getSchema(), schemaRes);
        }
      }

      for (FragmentMetadata frag : new FragmentMetadata[] {null, fragmentMeta}) {
        FragmentOperation.Overwrite bad =
            new FragmentOperation.Overwrite(
                Collections.singletonList(frag), testDataset.getSchema());
        assertThrows(
            RuntimeException.class,
            () -> bad.commit(allocator, datasetPath, Optional.of(999L), Collections.emptyMap()));
        assertEquals(0, allocator.getAllocatedMemory());
      }
    }
  }

  @Test
  void testEmptyFragments(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("testEmptyFragments").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      List<FragmentMetadata> fragments = testDataset.createNewFragment(0, 10);
      assertEquals(0, fragments.size());
    }
  }

  @Test
  void testMultiFragments(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("testMultiFragments").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      List<FragmentMetadata> fragments = testDataset.createNewFragment(20, 10);
      assertEquals(2, fragments.size());
    }
  }

  @Test
  void testDeleteRows(@TempDir Path tempDir) throws IOException {
    String testMethodName = new Object() {}.getClass().getEnclosingMethod().getName();
    String datasetPath = tempDir.resolve(testMethodName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset();

      int totalRows = 100;
      try (Dataset dataset2 = testDataset.write(1, totalRows)) {
        assertEquals(totalRows, dataset2.countRows());

        Fragment fragment = dataset2.getFragments().get(0);
        List<Integer> rowIndexes = readAllRows(fragment);

        // Case 1. Test delete some rows

        Collections.shuffle(rowIndexes);
        int deleteCount = rowIndexes.size() / 2;
        FragmentMetadata updateFragment = fragment.deleteRows(rowIndexes.subList(0, deleteCount));

        assertNotNull(updateFragment);
        assertNotNull(updateFragment.getDeletionFile());

        Update update =
            Update.builder()
                .updatedFragments(Collections.singletonList(updateFragment))
                .updateMode(Optional.of(Update.UpdateMode.RewriteRows))
                .build();
        Dataset dataset3;
        try (Transaction txn =
            new Transaction.Builder().readVersion(dataset2.version()).operation(update).build()) {
          dataset3 = new CommitBuilder(dataset2).execute(txn);
        }

        assertEquals(totalRows - deleteCount, dataset3.countRows());

        // Case 2. Test more some rows
        fragment = dataset3.getFragments().get(0);
        rowIndexes = readAllRows(fragment);

        int deleteCount2 = rowIndexes.size() / 2;
        updateFragment = fragment.deleteRows(rowIndexes.subList(0, deleteCount2));

        assertNotNull(updateFragment);
        assertNotNull(updateFragment.getDeletionFile());

        update =
            Update.builder()
                .updatedFragments(Collections.singletonList(updateFragment))
                .updateMode(Optional.of(Update.UpdateMode.RewriteRows))
                .build();
        Dataset dataset4;
        try (Transaction txn =
            new Transaction.Builder().readVersion(dataset3.version()).operation(update).build()) {
          dataset4 = new CommitBuilder(dataset3).execute(txn);
        }
        assertEquals(totalRows - deleteCount - deleteCount2, dataset4.countRows());

        // Case 3. Test delete all rows

        fragment = dataset4.getFragments().get(0);
        rowIndexes = readAllRows(fragment);

        updateFragment = fragment.deleteRows(rowIndexes);

        assertNull(updateFragment);

        update =
            Update.builder()
                .removedFragmentIds(Collections.singletonList(Long.valueOf(fragment.getId())))
                .updateMode(Optional.of(Update.UpdateMode.RewriteRows))
                .build();
        Dataset dataset5;
        try (Transaction txn =
            new Transaction.Builder().readVersion(dataset4.version()).operation(update).build()) {
          dataset5 = new CommitBuilder(dataset4).execute(txn);
        }

        assertEquals(0, dataset5.countRows());
      }
    }
  }

  private List<Integer> readAllRows(Fragment fragment) throws IOException {
    List<Long> rowAddrs = new ArrayList<>();

    LanceScanner scanner = fragment.newScan(new ScanOptions.Builder().withRowAddress(true).build());
    try (ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        UInt8Vector rowAddressVector = (UInt8Vector) root.getVector("_rowaddr");
        for (int i = 0; i < rowAddressVector.getValueCount(); i++) {
          rowAddrs.add(rowAddressVector.get(i));
        }
      }
    }

    return rowAddrs.stream().map(RowAddress::rowIndex).collect(Collectors.toList());
  }

  @Test
  void testWriteSparseOverlay(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("sparse_overlay").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      FragmentOperation.Append append =
          new FragmentOperation.Append(testDataset.createNewFragment(8, 4));
      try (Dataset dataset = Dataset.commit(allocator, datasetPath, append, Optional.of(1L))) {
        assertEquals(2, dataset.getFragments().size());
        Fragment fragment = dataset.getFragments().get(1);
        long readVersion = dataset.version();
        SourcedTransaction.Builder transaction = dataset.newTransactionBuilder();
        DataOverlay.DataOverlayGroup group;
        try (LanceScanner sourceScanner =
                fragment.newScan(new ScanOptions.Builder().withRowAddress(true).build());
            OverlayWriter writer = fragment.writeOverlay(List.of("id", "name"));
            ArrowReader sourceReader = sourceScanner.scanBatches()) {
          assertTrue(sourceReader.loadNextBatch());
          VectorSchemaRoot source = sourceReader.getVectorSchemaRoot();
          assertEquals(4, source.getRowCount());
          UInt8Vector rowAddresses = (UInt8Vector) source.getVector(MetadataColumns.ROWADDR);
          try (VectorSchemaRoot batch =
              VectorSchemaRoot.of(
                  new UInt8Vector(MetadataColumns.ROWADDR, allocator),
                  new IntVector("id", allocator))) {
            batch.allocateNew();
            ((UInt8Vector) batch.getVector(MetadataColumns.ROWADDR))
                .setSafe(0, rowAddresses.get(1));
            ((IntVector) batch.getVector("id")).setSafe(0, -1);
            batch.setRowCount(1);
            writer.writeBatch(batch);
          }
          try (VectorSchemaRoot batch =
              VectorSchemaRoot.of(
                  new UInt8Vector(MetadataColumns.ROWADDR, allocator),
                  new IntVector("id", allocator),
                  new VarCharVector("name", allocator))) {
            batch.allocateNew();
            ((UInt8Vector) batch.getVector(MetadataColumns.ROWADDR))
                .setSafe(0, rowAddresses.get(2));
            ((IntVector) batch.getVector("id")).setSafe(0, -2);
            ((VarCharVector) batch.getVector("name")).setNull(0);
            batch.setRowCount(1);
            writer.writeBatch(batch);
          }
          group = writer.finish().orElseThrow();
        }

        assertEquals(fragment.getId(), group.getFragmentId());
        assertEquals(1, group.getOverlays().size());
        assertFalse(group.getOverlays().get(0).getCoverage().isShared());
        assertEquals(0, dataset.countRows("id < 0"));

        try (SourcedTransaction staged =
                transaction
                    .operation(DataOverlay.builder().groups(List.of(group)).build())
                    .build();
            Dataset committed = staged.commit();
            LanceScanner scanner = committed.getFragments().get(1).newScan();
            ArrowReader reader = scanner.scanBatches()) {
          assertEquals(readVersion, staged.readVersion());
          assertEquals(readVersion + 1, committed.version());
          assertEquals(2, committed.countRows("id < 0"));
          assertTrue(reader.loadNextBatch());
          VectorSchemaRoot batch = reader.getVectorSchemaRoot();
          assertEquals(4, batch.getRowCount());
          IntVector ids = (IntVector) batch.getVector("id");
          VarCharVector names = (VarCharVector) batch.getVector("name");
          assertEquals(4, ids.get(0));
          assertEquals(-1, ids.get(1));
          assertEquals(-2, ids.get(2));
          assertEquals(7, ids.get(3));
          assertEquals("Person 5", names.getObject(1).toString());
          assertTrue(names.isNull(2));
        }
      }
    }
  }

  @Test
  void testWriteOverlayWithIndependentAllocator(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("independent_overlay_allocator").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      testDataset.write(1, 3).close();

      try (Dataset dataset = Dataset.open().uri(datasetPath).build()) {
        assertNotSame(allocator, dataset.allocator().getRoot());
        Fragment fragment = dataset.getFragments().get(0);
        SourcedTransaction.Builder transaction = dataset.newTransactionBuilder();
        DataOverlay.DataOverlayGroup group;
        try (LanceScanner scanner =
                fragment.newScan(new ScanOptions.Builder().withRowAddress(true).build());
            OverlayWriter writer = fragment.writeOverlay(List.of("id"));
            ArrowReader reader = scanner.scanBatches();
            VectorSchemaRoot batch =
                VectorSchemaRoot.of(
                    new UInt8Vector(MetadataColumns.ROWADDR, allocator),
                    new IntVector("id", allocator))) {
          assertTrue(reader.loadNextBatch());
          UInt8Vector rowAddresses =
              (UInt8Vector) reader.getVectorSchemaRoot().getVector(MetadataColumns.ROWADDR);
          batch.allocateNew();
          ((UInt8Vector) batch.getVector(0)).setSafe(0, rowAddresses.get(1));
          ((IntVector) batch.getVector(1)).setSafe(0, 42);
          batch.setRowCount(1);
          writer.writeBatch(batch);
          group = writer.finish().orElseThrow();
        }

        try (SourcedTransaction staged =
                transaction
                    .operation(DataOverlay.builder().groups(List.of(group)).build())
                    .build();
            Dataset committed = staged.commit()) {
          assertEquals(dataset.version() + 1, committed.version());
        }
      }
    }

    try (Dataset reopened = Dataset.open().uri(datasetPath).build()) {
      assertEquals(3, reopened.countRows());
      assertEquals(1, reopened.countRows("id = 42 AND name = 'Person 1'"));
    }
  }

  /**
   * A 2.3 dataset with {@code id} 1..2 and {@code d} stored as Decimal32(9, 2), in one fragment.
   */
  private static Dataset createDecimal32Dataset(RootAllocator allocator, String path)
      throws IOException {
    Dataset.write()
        .allocator(allocator)
        .schema(decimalSchema(new ArrowType.Decimal(9, 2, 32)))
        .uri(path)
        .dataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_NEXT)
        .execute()
        .close();
    try (VectorSchemaRoot root =
            decimal128Batch(allocator, null, new int[] {1, 2}, new String[] {"1.00", "2.00"});
        ArrowReader reader = toReader(allocator, root)) {
      return Dataset.write()
          .allocator(allocator)
          .reader(reader)
          .uri(path)
          .mode(WriteParams.WriteMode.APPEND)
          .dataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_NEXT)
          .execute();
    }
  }

  private static Schema decimalSchema(ArrowType.Decimal decimal) {
    return new Schema(
        Arrays.asList(
            Field.nullable("id", new ArrowType.Int(32, true)), Field.nullable("d", decimal)));
  }

  /**
   * Builds the Decimal128 batch Java callers send. With {@code rowAddresses}, the batch leads with
   * {@code _rowaddr} and carries only {@code d}, as an overlay of {@code d} expects.
   */
  private static VectorSchemaRoot decimal128Batch(
      RootAllocator allocator, long[] rowAddresses, int[] ids, String[] values) {
    Field d = Field.nullable("d", new ArrowType.Decimal(18, 2, 128));
    Schema schema =
        rowAddresses == null
            ? new Schema(Arrays.asList(Field.nullable("id", new ArrowType.Int(32, true)), d))
            : new Schema(
                Arrays.asList(
                    Field.nullable(MetadataColumns.ROWADDR, new ArrowType.Int(64, false)), d));
    VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
    root.allocateNew();
    for (int i = 0; i < values.length; i++) {
      if (rowAddresses == null) {
        ((IntVector) root.getVector("id")).setSafe(i, ids[i]);
      } else {
        ((UInt8Vector) root.getVector(MetadataColumns.ROWADDR)).setSafe(i, rowAddresses[i]);
      }
      ((DecimalVector) root.getVector("d")).setSafe(i, new BigDecimal(values[i]));
    }
    root.setRowCount(values.length);
    return root;
  }

  private static ArrowReader toReader(RootAllocator allocator, VectorSchemaRoot root)
      throws IOException {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
      writer.start();
      writer.writeBatch();
      writer.end();
    }
    return new ArrowStreamReader(new ByteArrayInputStream(out.toByteArray()), allocator);
  }

  /**
   * Java cannot build a Decimal32 vector, so an overlay of a Decimal32 column receives Decimal128
   * and lance-jni narrows it to the column type, as it does for dataset appends.
   */
  @Test
  void testWriteOverlayNarrowsDecimal128IntoDecimal32Column(@TempDir Path tempDir)
      throws Exception {
    String datasetPath = tempDir.resolve("decimal_overlay").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset = createDecimal32Dataset(allocator, datasetPath)) {
      Fragment fragment = dataset.getFragments().get(0);
      long secondRow = ((long) fragment.getId() << 32) | 1;
      SourcedTransaction.Builder transaction = dataset.newTransactionBuilder();
      DataOverlay.DataOverlayGroup group;
      try (OverlayWriter writer = fragment.writeOverlay(List.of("d"));
          VectorSchemaRoot batch =
              decimal128Batch(allocator, new long[] {secondRow}, null, new String[] {"-20.25"})) {
        writer.writeBatch(batch);
        group = writer.finish().orElseThrow();
      }

      try (SourcedTransaction staged =
              transaction.operation(DataOverlay.builder().groups(List.of(group)).build()).build();
          Dataset committed = staged.commit();
          LanceScanner scanner = committed.newScan();
          ArrowReader reader = scanner.scanBatches()) {
        assertTrue(reader.loadNextBatch());
        VectorSchemaRoot result = reader.getVectorSchemaRoot();
        assertEquals(2, result.getRowCount());
        DecimalVector d = (DecimalVector) result.getVector("d");
        assertEquals(new BigDecimal("1.00"), d.getObject(0));
        assertEquals(new BigDecimal("-20.25"), d.getObject(1));
      }
    }
  }

  /** A value that does not fit the column's precision fails the batch instead of becoming null. */
  @Test
  void testWriteOverlayRejectsDecimal128Overflow(@TempDir Path tempDir) throws IOException {
    String datasetPath = tempDir.resolve("decimal_overlay_overflow").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset = createDecimal32Dataset(allocator, datasetPath)) {
      Fragment fragment = dataset.getFragments().get(0);
      long firstRow = (long) fragment.getId() << 32;
      try (OverlayWriter writer = fragment.writeOverlay(List.of("d"));
          // Ten million at scale 2 needs 10 digits, one more than Decimal32(9, 2) holds.
          VectorSchemaRoot batch =
              decimal128Batch(
                  allocator, new long[] {firstRow}, null, new String[] {"10000000.00"})) {
        IllegalArgumentException error =
            assertThrows(IllegalArgumentException.class, () -> writer.writeBatch(batch));
        assertTrue(
            error.getMessage().contains("Column 'd' cannot be narrowed"), error.getMessage());
        assertTrue(error.getMessage().contains("Decimal32(9, 2)"), error.getMessage());
      }
    }
  }

  @Test
  void testWriteOverlayRejectsMixedAllocatorRoots(@TempDir Path tempDir) throws IOException {
    String datasetPath = tempDir.resolve("mixed_overlay_allocator_roots").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        RootAllocator valueAllocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      try (Dataset dataset = testDataset.write(1, 1)) {
        Fragment fragment = dataset.getFragments().get(0);
        try (OverlayWriter writer = fragment.writeOverlay(List.of("id"));
            VectorSchemaRoot batch =
                VectorSchemaRoot.of(
                    new UInt8Vector(MetadataColumns.ROWADDR, allocator),
                    new IntVector("id", valueAllocator))) {
          batch.allocateNew();
          ((UInt8Vector) batch.getVector(MetadataColumns.ROWADDR))
              .setSafe(0, (long) fragment.getId() << 32);
          ((IntVector) batch.getVector("id")).setSafe(0, 42);
          batch.setRowCount(1);

          assertThrows(IllegalArgumentException.class, () -> writer.writeBatch(batch));
        }
      }
    }
  }

  @Test
  void testOverlayWriterLifecycle(@TempDir Path tempDir) throws IOException {
    Path datasetDir = tempDir.resolve("overlay_writer_lifecycle");
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetDir.toString());
      testDataset.createEmptyDataset().close();
      try (Dataset dataset = testDataset.write(1, 4);
          VectorSchemaRoot batch =
              VectorSchemaRoot.of(
                  new UInt8Vector(MetadataColumns.ROWADDR, allocator),
                  new IntVector("id", allocator))) {
        Fragment fragment = dataset.getFragments().get(0);
        batch.allocateNew();
        ((UInt8Vector) batch.getVector(MetadataColumns.ROWADDR))
            .setSafe(0, (long) fragment.getId() << 32);
        ((IntVector) batch.getVector("id")).setSafe(0, -1);
        batch.setRowCount(1);

        assertThrows(IllegalArgumentException.class, () -> fragment.writeOverlay(List.of()));
        assertThrows(
            IllegalArgumentException.class,
            () -> fragment.writeOverlay(List.of(MetadataColumns.ROWADDR)));
        try (OverlayWriter writer = fragment.writeOverlay(List.of("id"))) {
          assertTrue(writer.finish().isEmpty());
          assertThrows(IllegalStateException.class, writer::finish);
          assertThrows(IllegalStateException.class, () -> writer.writeBatch(batch));
        }
        try (OverlayWriter writer = fragment.writeOverlay(List.of("id"))) {
          writer.writeBatch(batch);
        }
        try (Stream<Path> files = Files.list(datasetDir.resolve("data"))) {
          assertEquals(1, files.count());
        }
        assertEquals(0, dataset.countRows("id < 0"));
      }
    }
  }

  @Test
  void testMergeColumns(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("testMergeColumns").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.MergeColumnTestDataset testDataset =
          new TestUtils.MergeColumnTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();

      int rowCount = 21;
      FragmentMetadata fragmentMeta = testDataset.createNewFragment(rowCount);

      // Commit fragment
      FragmentOperation.Append appendOp = new FragmentOperation.Append(Arrays.asList(fragmentMeta));
      try (Dataset dataset = Dataset.commit(allocator, datasetPath, appendOp, Optional.of(1L))) {
        assertEquals(2, dataset.version());
        assertEquals(2, dataset.latestVersion());
        assertEquals(rowCount, dataset.countRows());
        Fragment fragment = dataset.getFragments().get(0);

        try (LanceScanner scanner = fragment.newScan()) {
          Schema schemaRes = scanner.schema();
          assertEquals(testDataset.getSchema(), schemaRes);
        }

        FragmentMergeResult mergeResult = testDataset.mergeColumn(fragment, 10);

        try (Transaction transaction =
            new Transaction.Builder()
                .readVersion(dataset.version())
                .operation(
                    Merge.builder()
                        .fragments(Collections.singletonList(mergeResult.getFragmentMetadata()))
                        .schema(mergeResult.getSchema().asArrowSchema())
                        .build())
                .build()) {
          try (Dataset newDs = new CommitBuilder(dataset).execute(transaction)) {
            assertEquals(3, newDs.version());
            assertEquals(3, newDs.latestVersion());
            Fragment newFrag = newDs.getFragments().get(0);
            try (LanceScanner scanner = newFrag.newScan()) {
              Schema schemaRes = scanner.schema();
              assertTrue(
                  schemaRes.getFields().stream()
                      .anyMatch(field -> field.getName().equals("new_col1")));
              assertTrue(
                  schemaRes.getFields().stream()
                      .anyMatch(field -> field.getName().equals("new_col2")));

              try (ArrowReader reader = scanner.scanBatches()) {
                assertTrue(reader.loadNextBatch());
                VectorSchemaRoot root = reader.getVectorSchemaRoot();
                VarCharVector newCol1Vec = (VarCharVector) root.getVector("new_col1");
                VarCharVector newCol2Vec = (VarCharVector) root.getVector("new_col2");
                assertEquals(21, newCol2Vec.getValueCount());

                // The first 10 rows are not null
                assertNotNull(newCol1Vec.get(9));
                // Remaining rows are null
                assertNull(newCol1Vec.get(10));
              }
            }
          }
        }
      }
    }
  }

  @Test
  void testFragmentStatistics(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("fragment_statistics").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();

      // Two fragments with different row counts
      FragmentMetadata frag1 = testDataset.createNewFragment(21);
      FragmentMetadata frag2 = testDataset.createNewFragment(9);
      FragmentOperation.Append appendOp = new FragmentOperation.Append(Arrays.asList(frag1, frag2));
      try (Dataset dataset = Dataset.commit(allocator, datasetPath, appendOp, Optional.of(1L))) {
        List<Fragment> fragments = dataset.getFragments();
        FragmentStatistics stats = dataset.getFragmentStatistics();
        assertEquals(fragments.size(), stats.size());

        // Parity with getFragments across all three arrays
        assertArrayEquals(fragments.stream().mapToInt(Fragment::getId).toArray(), stats.getIds());
        assertArrayEquals(
            fragments.stream().mapToLong(f -> f.metadata().getNumRows()).toArray(),
            stats.getRowCounts());
        assertArrayEquals(
            fragments.stream().mapToInt(f -> f.metadata().getFiles().size()).toArray(),
            stats.getDataFileNums());

        assertEquals(30, Arrays.stream(stats.getRowCounts()).sum());

        dataset.delete("id < 5");
        assertArrayEquals(new long[] {16, 4}, dataset.getFragmentStatistics().getRowCounts());
      }
    }
  }

  @Test
  void testFragmentStatisticsOnEmptyDataset(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("fragment_statistics_empty").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        assertEquals(0, dataset.getFragmentStatistics().size());
      }
    }
  }

  @Test
  void testColumnLayoutStatistics(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("column_layout_statistics").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      FragmentMetadata frag1 = testDataset.createNewFragment(10);
      FragmentMetadata frag2 = testDataset.createNewFragment(5);
      FragmentOperation.Append appendOp = new FragmentOperation.Append(Arrays.asList(frag1, frag2));
      try (Dataset dataset = Dataset.commit(allocator, datasetPath, appendOp, Optional.of(1L))) {
        ColumnLayoutStatistics stats = dataset.getColumnLayoutStatistics();
        assertEquals(2, stats.size());
        assertArrayEquals(
            dataset.getFragments().stream().mapToLong(f -> f.getId()).toArray(),
            stats.getFragmentIds());
        assertArrayEquals(new int[] {1, 1}, stats.getLiveFileCounts());
        assertArrayEquals(new int[] {2}, stats.getFieldsPerFile()[0]);
        assertTrue(stats.getFileSizes()[0][0] > 0);
        assertArrayEquals(new double[] {0.0, 0.0}, stats.getDeadSlotRatios());
        assertArrayEquals(new int[] {0, 0}, stats.getOverlayCounts());

        // Dropping a column leaves its id in the file that held it.
        dataset.dropColumns(Collections.singletonList("name"));
        ColumnLayoutStatistics dropped = dataset.getColumnLayoutStatistics();
        assertArrayEquals(new int[] {1}, dropped.getFieldsPerFile()[1]);
        assertArrayEquals(new double[] {0.5, 0.5}, dropped.getDeadSlotRatios());
      }
    }
  }

  @Test
  void testFragmentStatisticsPreservesLegacyMissingRowCount() {
    String historicalPath =
        Path.of("..", "test_data", "v0.7.5", "with_deletions")
            .toAbsolutePath()
            .normalize()
            .toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE);
        Dataset dataset = Dataset.open(historicalPath, allocator)) {
      FragmentStatistics stats = dataset.getFragmentStatistics();
      assertArrayEquals(new int[] {0}, stats.getIds());
      assertArrayEquals(new long[] {0}, stats.getRowCounts());
      assertArrayEquals(new int[] {1}, stats.getDataFileNums());
    }
  }

  @Test
  void testCountRowsConcurrentWithClose(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("count_rows_close_race").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      FragmentMetadata fragmentMeta = testDataset.createNewFragment(100);
      FragmentOperation.Append appendOp = new FragmentOperation.Append(Arrays.asList(fragmentMeta));
      Dataset dataset = Dataset.commit(allocator, datasetPath, appendOp, Optional.of(1L));
      Fragment fragment = dataset.getFragments().get(0);

      int threadCount = 8;
      ExecutorService executor = Executors.newFixedThreadPool(threadCount);
      try {
        CountDownLatch start = new CountDownLatch(1);
        List<Future<?>> futures = new ArrayList<>();
        for (int i = 0; i < threadCount; i++) {
          futures.add(
              executor.submit(
                  () -> {
                    start.await();
                    // Hammer countRows until close() wins the race. The only acceptable
                    // failure is the "Dataset is closed" rejection; anything else (a native
                    // crash or "Null pointer in rust value from Java") means the native
                    // handle was released while still in use.
                    while (true) {
                      try {
                        fragment.countRows();
                      } catch (IllegalArgumentException e) {
                        assertEquals("Dataset is closed", e.getMessage());
                        return null;
                      }
                    }
                  }));
        }
        start.countDown();
        Thread.sleep(50);
        dataset.close();
        for (Future<?> future : futures) {
          future.get(30, TimeUnit.SECONDS);
        }
      } finally {
        executor.shutdownNow();
      }
    }
  }

  @Test
  void testAddColumnsByReader(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("testAddColumnsByReader").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.MergeColumnTestDataset testDataset =
          new TestUtils.MergeColumnTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();

      int rowCount = 21;
      FragmentMetadata fragmentMeta = testDataset.createNewFragment(rowCount);
      FragmentOperation.Append appendOp = new FragmentOperation.Append(Arrays.asList(fragmentMeta));
      try (Dataset dataset = Dataset.commit(allocator, datasetPath, appendOp, Optional.of(1L))) {
        Fragment fragment = dataset.getFragments().get(0);

        // The stream carries only the new column, one value per fragment row in row order;
        // several small batches exercise the positional zip across batch boundaries. A read
        // batch size of 5 against stream batches of 8 forces stream batches to be sliced at
        // non-zero offsets, which the nulls in the stream must survive.
        FragmentMergeResult result;
        try (ArrowStreamReader reader = newColumnStream(allocator, rowCount, 8);
            ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
          Data.exportArrayStream(allocator, reader, stream);
          result = fragment.addColumns(stream, Optional.of(5L));
        }

        try (Transaction transaction =
            new Transaction.Builder()
                .readVersion(dataset.version())
                .operation(
                    Merge.builder()
                        .fragments(Collections.singletonList(result.getFragmentMetadata()))
                        .schema(result.getSchema().asArrowSchema())
                        .build())
                .build()) {
          try (Dataset newDs = new CommitBuilder(dataset).execute(transaction)) {
            try (LanceScanner scanner = newDs.getFragments().get(0).newScan();
                ArrowReader batches = scanner.scanBatches()) {
              int row = 0;
              while (batches.loadNextBatch()) {
                VectorSchemaRoot root = batches.getVectorSchemaRoot();
                BigIntVector val = (BigIntVector) root.getVector("val");
                for (int i = 0; i < root.getRowCount(); i++, row++) {
                  if (row % 3 == 0) {
                    assertTrue(val.isNull(i), "row " + row + " should be null");
                  } else {
                    assertEquals(row * 2L, val.get(i));
                  }
                }
              }
              assertEquals(rowCount, row);
            }
          }
        }

        // The stream must cover every live row exactly once: one row short or one row long
        // must fail instead of silently misaligning values.
        assertAddColumnsRejected(allocator, fragment, rowCount - 1, Optional.empty());
        assertAddColumnsRejected(allocator, fragment, rowCount + 1, Optional.empty());
        // The batch size must fit a u32.
        assertAddColumnsRejected(allocator, fragment, rowCount, Optional.of(-1L));
      }
    }
  }

  private static void assertAddColumnsRejected(
      RootAllocator allocator, Fragment fragment, int rows, Optional<Long> batchSize)
      throws IOException {
    try (ArrowStreamReader reader = newColumnStream(allocator, rows, 8);
        ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
      Data.exportArrayStream(allocator, reader, stream);
      assertThrows(IllegalArgumentException.class, () -> fragment.addColumns(stream, batchSize));
    }
  }

  private static ArrowStreamReader newColumnStream(RootAllocator allocator, int rows, int batchSize)
      throws IOException {
    Schema schema =
        new Schema(
            Collections.singletonList(Field.nullable("val", new ArrowType.Int(64, true))), null);
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
        ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
      writer.start();
      for (int start = 0; start < rows; start += batchSize) {
        int batchRows = Math.min(batchSize, rows - start);
        root.allocateNew();
        BigIntVector val = (BigIntVector) root.getVector("val");
        for (int i = 0; i < batchRows; i++) {
          // Every third row is null to check nulls line up with their rows.
          if ((start + i) % 3 == 0) {
            val.setNull(i);
          } else {
            val.setSafe(i, (start + i) * 2L);
          }
        }
        root.setRowCount(batchRows);
        writer.writeBatch();
      }
      writer.end();
    }
    return new ArrowStreamReader(new ByteArrayInputStream(out.toByteArray()), allocator);
  }

  @Test
  void testHighBitUnsignedFragmentId(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("high_bit_fragment_id").toString();
    int highBitId = Integer.MIN_VALUE;
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset empty = testDataset.createEmptyDataset();
          Dataset first = testDataset.write(empty.version(), 3);
          Transaction reserve =
              new Transaction.Builder()
                  .readVersion(first.version())
                  .operation(ReserveFragments.builder().numFragments(Integer.MAX_VALUE).build())
                  .build();
          Dataset reserved = new CommitBuilder(first).execute(reserve);
          Dataset ds = testDataset.write(reserved.version(), 3)) {
        assertEquals(0, ds.getFragment(0).getId());
        Fragment highFragment = ds.getFragment(highBitId);
        assertEquals(highBitId, highFragment.getId());
        assertEquals(highBitId, new Fragment(ds, highBitId).getId());
        int missingHighId = 0x8000_0099;
        assertEquals(
            "Fragment " + Integer.toUnsignedString(missingHighId) + " does not exist",
            assertThrows(NullPointerException.class, () -> ds.getFragment(missingHighId))
                .getMessage());

        // 1. countRows() and newScan()
        assertEquals(3, highFragment.countRows());
        try (LanceScanner scanner = highFragment.newScan();
            ArrowReader batches = scanner.scanBatches()) {
          assertTrue(batches.loadNextBatch());
          assertEquals(3, batches.getVectorSchemaRoot().getRowCount());
        }

        // 2. addColumns()
        try (ArrowStreamReader reader = newColumnStream(allocator, 3, 3);
            ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
          Data.exportArrayStream(allocator, reader, stream);
          FragmentMergeResult added = highFragment.addColumns(stream, Optional.empty());
          assertEquals(highBitId, added.getFragmentMetadata().getId());
        }

        // 3. mergeColumns()
        Schema mergeSchema =
            new Schema(
                Arrays.asList(
                    Field.nullable("id", new ArrowType.Int(32, true)),
                    Field.nullable("extra", new ArrowType.Int(32, true))));
        ByteArrayOutputStream mergeBytes = new ByteArrayOutputStream();
        try (VectorSchemaRoot root = VectorSchemaRoot.create(mergeSchema, allocator);
            ArrowStreamWriter writer = new ArrowStreamWriter(root, null, mergeBytes)) {
          writer.start();
          root.allocateNew();
          ((IntVector) root.getVector("id")).setSafe(0, 0);
          ((IntVector) root.getVector("extra")).setSafe(0, 300);
          root.setRowCount(1);
          writer.writeBatch();
          writer.end();
        }
        try (ArrowStreamReader reader =
                new ArrowStreamReader(
                    new ByteArrayInputStream(mergeBytes.toByteArray()), allocator);
            ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
          Data.exportArrayStream(allocator, reader, stream);
          FragmentMergeResult merged = highFragment.mergeColumns(stream, "id", "id");
          assertEquals(highBitId, merged.getFragmentMetadata().getId());
        }

        // 4. updateColumns()
        Schema updateSchema =
            new Schema(
                Arrays.asList(
                    Field.nullable("id", new ArrowType.Int(32, true)),
                    Field.nullable("name", new ArrowType.Utf8())));
        ByteArrayOutputStream updateBytes = new ByteArrayOutputStream();
        try (VectorSchemaRoot root = VectorSchemaRoot.create(updateSchema, allocator);
            ArrowStreamWriter writer = new ArrowStreamWriter(root, null, updateBytes)) {
          writer.start();
          root.allocateNew();
          ((IntVector) root.getVector("id")).setSafe(0, 1);
          ((VarCharVector) root.getVector("name"))
              .setSafe(0, "Updated 1".getBytes(StandardCharsets.UTF_8));
          root.setRowCount(1);
          writer.writeBatch();
          writer.end();
        }
        try (ArrowStreamReader reader =
                new ArrowStreamReader(
                    new ByteArrayInputStream(updateBytes.toByteArray()), allocator);
            ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
          Data.exportArrayStream(allocator, reader, stream);
          FragmentUpdateResult updated = highFragment.updateColumns(stream, "id", "id");
          assertEquals(highBitId, updated.getUpdatedFragment().getId());
        }

        // 5. deleteRows()
        FragmentMetadata deleted = highFragment.deleteRows(Collections.singletonList(0));
        assertNotNull(deleted);
        assertEquals(highBitId, deleted.getId());
        assertEquals(2, deleted.getNumRows());
      }
    }
  }
}
