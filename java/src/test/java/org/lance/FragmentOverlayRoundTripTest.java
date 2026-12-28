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
import org.lance.compaction.CompactionMode;
import org.lance.compaction.CompactionOptions;
import org.lance.compaction.CompactionPlan;
import org.lance.compaction.CompactionTask;
import org.lance.compaction.RewriteResult;
import org.lance.fragment.FragmentMergeResult;
import org.lance.fragment.OverlayWriter;
import org.lance.index.Index;
import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexType;
import org.lance.index.scalar.ScalarIndexParams;
import org.lance.ipc.LanceScanner;
import org.lance.ipc.ScanOptions;
import org.lance.operation.DataOverlay;
import org.lance.operation.Merge;
import org.lance.operation.Overwrite;

import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.UInt8Vector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Reproducer tests for Java FragmentMetadata round trips dropping data overlays.
 *
 * <p>Uses only public Java APIs present before the fix so the suite compiles and fails cleanly on
 * unmodified main (RED gate). Post-fix API assertions live in {@link FragmentOverlayMetadataTest}.
 */
public class FragmentOverlayRoundTripTest {

  @ParameterizedTest
  @EnumSource(
      value = CompactionMode.class,
      names = {"REENCODE", "TRY_BINARY_COPY"})
  void testDistributedCompactionKeepsOverlayValues(CompactionMode mode, @TempDir Path tempDir)
      throws Exception {
    String datasetPath = tempDir.resolve("compact_" + mode.name()).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture = new TestUtils.SimpleTestDataset(allocator, datasetPath);
      fixture.createEmptyDataset().close();
      FragmentMetadata frag0 = fixture.createNewFragment(10);
      FragmentMetadata frag1 = fixture.createNewFragment(10);
      try (Dataset appended =
              Dataset.commit(
                  allocator,
                  datasetPath,
                  new FragmentOperation.Append(List.of(frag0, frag1)),
                  Optional.of(1L));
          Dataset dataset =
              overlayId(allocator, appended, appended.getFragments().get(0), 3, 100)) {
        assertEquals(1, dataset.countRows("id = 100"));
        assertEquals(1, dataset.countRows("id = 3"));

        CompactionOptions options =
            CompactionOptions.builder()
                .withTargetRowsPerFragment(100)
                .withCompactionMode(mode)
                .build();
        CompactionPlan plan = Compaction.planCompaction(dataset, options);
        assertEquals(1, plan.getCompactionTasks().size());
        CompactionTask task = serializeAndDeserialize(plan.getCompactionTasks().get(0));
        RewriteResult result = serializeAndDeserialize(task.execute(dataset));
        Compaction.commitCompaction(dataset, List.of(result), plan.getCompactionOptions());

        dataset.checkoutLatest();
        assertEquals(1, dataset.getFragments().size());
        assertEquals(1, dataset.countRows("id = 100"));
        assertEquals(1, dataset.countRows("id = 3"));
      }
    }
  }

  @Test
  void testMergeKeepsOverlayValues(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("merge_overlay").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.MergeColumnTestDataset fixture =
          new TestUtils.MergeColumnTestDataset(allocator, datasetPath);
      fixture.createEmptyDataset().close();
      try (Dataset appended = fixture.write(1, 10);
          Dataset overlaid =
              overlayId(allocator, appended, appended.getFragments().get(0), 3, 100)) {
        assertEquals(1, overlaid.countRows("id = 100"));
        assertEquals(0, overlaid.countRows("id = 3"));

        FragmentMergeResult mergeResult = fixture.mergeColumn(overlaid.getFragments().get(0), 10);
        try (Transaction txn =
                new Transaction.Builder()
                    .readVersion(overlaid.version())
                    .operation(
                        Merge.builder()
                            .fragments(List.of(mergeResult.getFragmentMetadata()))
                            .schema(mergeResult.getSchema().asArrowSchema())
                            .build())
                    .build();
            Dataset merged = new CommitBuilder(overlaid).execute(txn)) {
          assertEquals(1, merged.countRows("id = 100"));
          assertEquals(0, merged.countRows("id = 3"));
          assertTrue(
              merged.getSchema().getFields().stream()
                  .anyMatch(field -> field.getName().equals("new_col1")));
        }
      }
    }
  }

  @Test
  void testOverwriteOperationKeepsOverlayValues(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("overwrite_op_overlay").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture = new TestUtils.SimpleTestDataset(allocator, datasetPath);
      fixture.createEmptyDataset().close();
      try (Dataset appended = fixture.write(1, 10);
          Dataset overlaid =
              overlayId(allocator, appended, appended.getFragments().get(0), 3, 100)) {
        assertEquals(1, overlaid.countRows("id = 100"));
        assertEquals(0, overlaid.countRows("id = 3"));

        FragmentMetadata existing = overlaid.getFragments().get(0).metadata();
        try (Transaction txn =
                new Transaction.Builder()
                    .readVersion(overlaid.version())
                    .operation(
                        Overwrite.builder()
                            .fragments(List.of(existing))
                            .schema(overlaid.getSchema())
                            .build())
                    .build();
            Dataset overwritten = new CommitBuilder(overlaid).execute(txn)) {
          assertEquals(1, overwritten.countRows("id = 100"));
          assertEquals(0, overwritten.countRows("id = 3"));
        }
      }
    }
  }

  @Test
  void testFragmentOperationOverwriteKeepsOverlayValues(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("frag_op_overwrite_overlay").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture = new TestUtils.SimpleTestDataset(allocator, datasetPath);
      fixture.createEmptyDataset().close();
      try (Dataset appended = fixture.write(1, 10);
          Dataset overlaid =
              overlayId(allocator, appended, appended.getFragments().get(0), 3, 100)) {
        assertEquals(1, overlaid.countRows("id = 100"));
        assertEquals(0, overlaid.countRows("id = 3"));

        FragmentMetadata existing = overlaid.getFragments().get(0).metadata();
        FragmentOperation.Overwrite overwrite =
            new FragmentOperation.Overwrite(List.of(existing), overlaid.getSchema());
        try (Dataset overwritten =
            Dataset.commit(allocator, datasetPath, overwrite, Optional.of(overlaid.version()))) {
          assertEquals(1, overwritten.countRows("id = 100"));
          assertEquals(0, overwritten.countRows("id = 3"));
        }
      }
    }
  }

  @Test
  void testDistributedCompactionPrunesStaleIndex(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("compact_stale_index").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture = new TestUtils.SimpleTestDataset(allocator, datasetPath);
      fixture.createEmptyDataset().close();
      FragmentMetadata frag0 = fixture.createNewFragment(10);
      FragmentMetadata frag1 = fixture.createNewFragment(10);
      try (Dataset appended =
          Dataset.commit(
              allocator,
              datasetPath,
              new FragmentOperation.Append(List.of(frag0, frag1)),
              Optional.of(1L))) {
        IndexParams indexParams =
            IndexParams.builder().setScalarIndexParams(ScalarIndexParams.create("btree")).build();
        IndexOptions indexOptions =
            IndexOptions.builder(List.of("id"), IndexType.BTREE, indexParams)
                .withIndexName("id_btree")
                .replace(true)
                .build();
        appended.createIndex(indexOptions);
        int firstFragId = appended.getFragments().get(0).getId();
        Index beforeIndex = findIndex(appended, "id_btree");
        assertTrue(beforeIndex.fragments().orElseThrow().contains(firstFragId));

        try (Dataset dataset =
            overlayId(allocator, appended, appended.getFragments().get(0), 3, 100)) {
          assertEquals(1, dataset.countRows("id = 100"));
          assertEquals(1, dataset.countRows("id = 3"));

          CompactionOptions options =
              CompactionOptions.builder()
                  .withTargetRowsPerFragment(100)
                  .withCompactionMode(CompactionMode.REENCODE)
                  .build();
          CompactionPlan plan = Compaction.planCompaction(dataset, options);
          assertEquals(1, plan.getCompactionTasks().size());
          CompactionTask task = serializeAndDeserialize(plan.getCompactionTasks().get(0));
          RewriteResult result = serializeAndDeserialize(task.execute(dataset));
          Compaction.commitCompaction(dataset, List.of(result), plan.getCompactionOptions());

          dataset.checkoutLatest();
          assertEquals(1, dataset.getFragments().size());
          int newFragId = dataset.getFragments().get(0).getId();
          Index afterIndex = findIndex(dataset, "id_btree");
          assertTrue(
              afterIndex.fragments().map(frags -> !frags.contains(newFragId)).orElse(true),
              "Expected compacted fragment "
                  + newFragId
                  + " to be pruned from stale index coverage");
          assertEquals(1, dataset.countRows("id = 100"));
          assertEquals(1, dataset.countRows("id = 3"));
          assertEquals(1, countScannedRows(dataset, "id = 100"));
          assertEquals(1, countScannedRows(dataset, "id = 3"));
        }
      }
    }
  }

  /** Commits a shared overlay that sets {@code id} to {@code value} at one row of the fragment. */
  static Dataset overlayId(
      RootAllocator allocator, Dataset dataset, Fragment fragment, int offset, int value)
      throws Exception {
    DataOverlay.DataOverlayGroup group;
    try (OverlayWriter writer = fragment.writeOverlay(List.of("id"));
        VectorSchemaRoot batch =
            VectorSchemaRoot.of(
                new UInt8Vector(MetadataColumns.ROWADDR, allocator),
                new IntVector("id", allocator))) {
      batch.allocateNew();
      ((UInt8Vector) batch.getVector(MetadataColumns.ROWADDR))
          .setSafe(0, ((long) fragment.getId() << 32) | offset);
      ((IntVector) batch.getVector("id")).setSafe(0, value);
      batch.setRowCount(1);
      writer.writeBatch(batch);
      group = writer.finish().orElseThrow();
    }
    try (Transaction transaction =
        new Transaction.Builder()
            .readVersion(dataset.version())
            .operation(DataOverlay.builder().groups(List.of(group)).build())
            .build()) {
      return new CommitBuilder(dataset).execute(transaction);
    }
  }

  /** Commits a per-field (sparse) overlay updating {@code id} at row 1 and both columns at 2. */
  static Dataset overlaySparse(RootAllocator allocator, Dataset dataset, Fragment fragment)
      throws Exception {
    DataOverlay.DataOverlayGroup group;
    long baseAddr = (long) fragment.getId() << 32;
    try (OverlayWriter writer = fragment.writeOverlay(List.of("id", "name"))) {
      try (VectorSchemaRoot batch =
          VectorSchemaRoot.of(
              new UInt8Vector(MetadataColumns.ROWADDR, allocator),
              new IntVector("id", allocator))) {
        batch.allocateNew();
        ((UInt8Vector) batch.getVector(MetadataColumns.ROWADDR)).setSafe(0, baseAddr | 1);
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
        ((UInt8Vector) batch.getVector(MetadataColumns.ROWADDR)).setSafe(0, baseAddr | 2);
        ((IntVector) batch.getVector("id")).setSafe(0, -2);
        ((VarCharVector) batch.getVector("name")).setNull(0);
        batch.setRowCount(1);
        writer.writeBatch(batch);
      }
      group = writer.finish().orElseThrow();
    }
    try (Transaction transaction =
        new Transaction.Builder()
            .readVersion(dataset.version())
            .operation(DataOverlay.builder().groups(List.of(group)).build())
            .build()) {
      return new CommitBuilder(dataset).execute(transaction);
    }
  }

  static <T> T serializeAndDeserialize(T object) throws IOException, ClassNotFoundException {
    ByteArrayOutputStream outputStream = new ByteArrayOutputStream();
    try (ObjectOutputStream out = new ObjectOutputStream(outputStream)) {
      out.writeObject(object);
    }
    try (ObjectInputStream in =
        new ObjectInputStream(new ByteArrayInputStream(outputStream.toByteArray()))) {
      @SuppressWarnings("unchecked")
      T deserialized = (T) in.readObject();
      return deserialized;
    }
  }

  private static Index findIndex(Dataset dataset, String name) {
    return dataset.getIndexes().stream()
        .filter(index -> name.equals(index.name()))
        .findFirst()
        .orElseThrow();
  }

  private static long countScannedRows(Dataset dataset, String filter) throws Exception {
    ScanOptions scanOptions = new ScanOptions.Builder().filter(filter).build();
    long count = 0;
    try (LanceScanner scanner = dataset.newScan(scanOptions);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        count += reader.getVectorSchemaRoot().getRowCount();
      }
    }
    return count;
  }
}
