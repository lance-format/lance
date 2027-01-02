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

import org.lance.fragment.DataFile;
import org.lance.index.Index;
import org.lance.index.IndexFile;
import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexType;
import org.lance.index.scalar.ScalarIndexParams;
import org.lance.memwal.CompactedSsTable;
import org.lance.memwal.InitializeMemWalParams;
import org.lance.operation.Append;
import org.lance.operation.Clone;
import org.lance.operation.CreateIndex;
import org.lance.operation.DataOverlay;
import org.lance.operation.DataReplacement;
import org.lance.operation.Delete;
import org.lance.operation.KeyExistenceFilter;
import org.lance.operation.Merge;
import org.lance.operation.Operation;
import org.lance.operation.Overwrite;
import org.lance.operation.Project;
import org.lance.operation.ReserveFragments;
import org.lance.operation.Restore;
import org.lance.operation.Rewrite;
import org.lance.operation.RewrittenIndex;
import org.lance.operation.SchemaOperation;
import org.lance.operation.Update;
import org.lance.operation.UpdateBases;
import org.lance.operation.UpdateConfig;
import org.lance.operation.UpdateMap;
import org.lance.operation.UpdateMemWalState;

import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.beans.Introspector;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class TransactionTest {

  private static final byte[] OFFSETS_1_3_5 =
      new byte[] {0x3A, 0x30, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0x10, 0, 0, 0, 1, 0, 3, 0, 5, 0};

  @Test
  public void testReadTransactionCreateIndex(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("read_transaction_create_index").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      try (Dataset dataset = testDataset.createEmptyDataset()) {
        assertEquals(1, dataset.version());
      }

      try (Dataset dataset = testDataset.write(1, 10)) {
        ScalarIndexParams scalarParams = ScalarIndexParams.create("btree", "{\"zone_size\": 2048}");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(scalarParams).build();

        dataset.createIndex(
            IndexOptions.builder(Collections.singletonList("id"), IndexType.BTREE, indexParams)
                .withIndexName("btree_id_index")
                .build());

        assertTrue(
            dataset.listIndexes().contains("btree_id_index"),
            "Expected 'btree_id_index' to be created");

        Transaction readTx = dataset.readTransaction().orElse(null);
        assertNotNull(readTx, "readTransaction() should return a transaction for CreateIndex");
        assertEquals("CreateIndex", readTx.operation().name());

        assertInstanceOf(CreateIndex.class, readTx.operation());
        CreateIndex op = (CreateIndex) readTx.operation();
        assertFalse(op.getNewIndices().isEmpty(), "newIndices should not be empty for CreateIndex");
        assertTrue(
            op.getRemovedIndices().isEmpty(), "removedIndices should be empty for CreateIndex");
        assertEquals("btree_id_index", (op.getNewIndices().get(0).name()));
        Index readIndex = op.getNewIndices().get(0);
        assertTrue(readIndex.getFiles().isPresent());
        assertEquals(
            readIndex.getSizeBytes().orElseThrow().longValue(),
            readIndex.getFiles().orElseThrow().stream().mapToLong(IndexFile::getSizeBytes).sum());
      }
    }
  }

  @Test
  public void testCreateIndexRoundTripsLocalFragmentAliases(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("create_index_local_fragment_aliases").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      try (Dataset dataset = testDataset.createEmptyDataset()) {
        assertEquals(1, dataset.version());
      }

      try (Dataset ignored = testDataset.write(1, 5)) {}

      Index originalIndex;
      long readVersion;
      try (Dataset dataset = testDataset.write(2, 5)) {
        ScalarIndexParams scalarParams = ScalarIndexParams.create("btree", "{\"zone_size\": 2048}");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(scalarParams).build();
        dataset.createIndex(
            IndexOptions.builder(Collections.singletonList("id"), IndexType.BTREE, indexParams)
                .withIndexName("btree_id_index")
                .build());
        CreateIndex op = (CreateIndex) dataset.readTransaction().orElseThrow().operation();
        originalIndex = op.getNewIndices().get(0);
        readVersion = dataset.version();
      }

      Map<Long, Long> aliases = Collections.singletonMap(0L, 1L);
      Index aliasedIndex =
          Index.builder()
              .uuid(originalIndex.uuid())
              .name(originalIndex.name())
              .fields(originalIndex.fields())
              .datasetVersion(originalIndex.datasetVersion())
              .indexVersion(originalIndex.indexVersion())
              .fragments(Collections.singletonList(1))
              .localFragmentAliases(aliases)
              .build();

      try (Dataset dataset = Dataset.open(datasetPath, allocator);
          Transaction txn =
              new Transaction.Builder()
                  .readVersion(readVersion)
                  .operation(
                      CreateIndex.builder()
                          .withNewIndices(Collections.singletonList(aliasedIndex))
                          .withRemovedIndices(Collections.singletonList(originalIndex))
                          .build())
                  .build();
          Dataset committed = new CommitBuilder(dataset).execute(txn)) {
        assertEquals(readVersion + 1, committed.version());
      }

      try (Dataset reopened = Dataset.open(datasetPath, allocator)) {
        CreateIndex op = (CreateIndex) reopened.readTransaction().orElseThrow().operation();
        assertEquals(1, op.getNewIndices().size());
        assertEquals(aliases, op.getNewIndices().get(0).localFragmentAliases());
      }
    }
  }

  @Test
  public void testCommitToUri(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("testCommitToUri").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      Schema schema = testDataset.getSchema();

      // Create fragments at the dataset path
      FragmentMetadata fragmentMeta = testDataset.createNewFragment(20);

      // Build a transaction targeting a URI (no existing dataset)
      try (Transaction txn =
          new Transaction.Builder()
              .operation(
                  Overwrite.builder()
                      .fragments(Collections.singletonList(fragmentMeta))
                      .schema(schema)
                      .build())
              .build()) {
        try (Dataset committedDataset = new CommitBuilder(datasetPath, allocator).execute(txn)) {
          assertEquals(1, committedDataset.version());
          assertEquals(20, committedDataset.countRows());
          try (Transaction read = committedDataset.readTransaction().orElseThrow()) {
            Overwrite operation = assertInstanceOf(Overwrite.class, read.operation());
            assertTrue(operation.getInitialBases().isEmpty());
            assertTrue(operation.configUpsertValues().isEmpty());
          }
        }
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {true, false})
  void testAppendIdempotency(boolean useUri, @TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("append_idempotency").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset = new TestUtils.SimpleTestDataset(allocator, path);
      try (Dataset base = testDataset.createEmptyDataset();
          Transaction first =
              new Transaction.Builder()
                  .readVersion(base.version())
                  .operation(
                      Append.builder().fragments(List.of(testDataset.createNewFragment(2))).build())
                  .transactionProperties(Map.of("job_id", "a"))
                  .build();
          Transaction second =
              new Transaction.Builder()
                  .readVersion(base.version())
                  .operation(
                      Append.builder().fragments(List.of(testDataset.createNewFragment(3))).build())
                  .transactionProperties(Map.of("job_id", "b"))
                  .build()) {
        CommitBuilder builder =
            useUri ? new CommitBuilder(path, allocator) : new CommitBuilder(base);
        builder.appendIdempotencyProperty("missing");
        IllegalArgumentException error =
            assertThrows(IllegalArgumentException.class, () -> builder.execute(first));
        assertTrue(error.getMessage().contains("missing"));

        builder.appendIdempotencyProperty("job_id");
        try (Dataset a = builder.execute(first);
            Dataset b = builder.execute(second)) {
          assertEquals(2, a.version());
          assertEquals(3, b.version());
        }
        AppendAlreadyCommittedException replay =
            assertThrows(AppendAlreadyCommittedException.class, () -> builder.execute(first));
        assertEquals(2, replay.getCommittedVersion());
        try (Dataset latest = Dataset.open(path, allocator)) {
          assertEquals(3, latest.version());
          assertEquals(5, latest.countRows());
        }
      }
    }
  }

  @Test
  public void testTagRoundTrip(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("testTagRoundTrip").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        FragmentMetadata fragmentMeta = testDataset.createNewFragment(10);

        try (Transaction txn =
            new Transaction.Builder()
                .readVersion(dataset.version())
                .tag("v1.0")
                .operation(
                    Append.builder().fragments(Collections.singletonList(fragmentMeta)).build())
                .build()) {
          assertEquals("v1.0", txn.tag().orElse(null));

          try (Dataset committed = new CommitBuilder(dataset).execute(txn)) {
            Transaction readTx = committed.readTransaction().orElse(null);
            assertNotNull(readTx);
            assertEquals("v1.0", readTx.tag().orElse(null));
          }
        }
      }
    }
  }

  @Test
  public void testEmptyTransactionMetadataCanonicalization(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("empty_transaction_metadata").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      FragmentMetadata fragment = testDataset.createNewFragment(1);
      try (Dataset dataset = testDataset.createEmptyDataset();
          Transaction transaction =
              new Transaction.Builder()
                  .readVersion(dataset.version())
                  .tag("")
                  .transactionProperties(Collections.emptyMap())
                  .operation(
                      Append.builder().fragments(Collections.singletonList(fragment)).build())
                  .build()) {
        assertTrue(transaction.tag().isEmpty());
        assertTrue(transaction.transactionProperties().isEmpty());
        try (Dataset committed = new CommitBuilder(dataset).execute(transaction);
            Transaction read = committed.readTransaction().orElseThrow()) {
          assertTrue(read.tag().isEmpty());
          assertTrue(read.transactionProperties().isEmpty());
        }
      }
    }
  }

  @Test
  public void testTransactionPropertiesRoundTrip(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("testTransactionPropertiesRoundTrip").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        FragmentMetadata fragmentMeta = testDataset.createNewFragment(10);

        Map<String, String> properties = new HashMap<>();
        properties.put("source", "ingestion-pipeline");
        properties.put("batchId", "42");

        try (Transaction txn =
            new Transaction.Builder()
                .readVersion(dataset.version())
                .transactionProperties(properties)
                .operation(
                    Append.builder().fragments(Collections.singletonList(fragmentMeta)).build())
                .build()) {
          try (Dataset committed = new CommitBuilder(dataset).execute(txn)) {
            Transaction readTx = committed.readTransaction().orElse(null);
            assertNotNull(readTx);
            Map<String, String> readProps = readTx.transactionProperties().orElse(null);
            assertNotNull(readProps);
            assertEquals("ingestion-pipeline", readProps.get("source"));
            assertEquals("42", readProps.get("batchId"));
          }
        }
      }
    }
  }

  @Test
  public void testCustomUuid(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("testCustomUuid").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        FragmentMetadata fragmentMeta = testDataset.createNewFragment(10);

        String customUuid = "custom-uuid-12345";
        try (Transaction txn =
            new Transaction.Builder()
                .readVersion(dataset.version())
                .uuid(customUuid)
                .operation(
                    Append.builder().fragments(Collections.singletonList(fragmentMeta)).build())
                .build()) {
          assertEquals(customUuid, txn.uuid());

          try (Dataset committed = new CommitBuilder(dataset).execute(txn)) {
            Transaction readTx = committed.readTransaction().orElse(null);
            assertNotNull(readTx);
            assertEquals(customUuid, readTx.uuid());
          }
        }
      }
    }
  }

  @Test
  public void testCloneRoundTrip(@TempDir Path tempDir) {
    String sourcePath = tempDir.resolve("clone_source").toString();
    String targetPath = tempDir.resolve("clone_target").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset sourceDataset =
          new TestUtils.SimpleTestDataset(allocator, sourcePath);
      sourceDataset.createEmptyDataset().close();
      try (Dataset source = sourceDataset.write(1, 10);
          Transaction transaction =
              new Transaction.Builder()
                  .readVersion(source.version())
                  .operation(
                      Clone.builder()
                          .shallow(true)
                          .refVersion(source.version())
                          .refPath(sourcePath)
                          .build())
                  .build();
          Dataset cloned = new CommitBuilder(targetPath, allocator).execute(transaction);
          Transaction read = cloned.readTransaction().orElseThrow()) {
        assertInstanceOf(Clone.class, read.operation());
        Clone clone = (Clone) read.operation();
        assertEquals(
            Clone.builder().shallow(true).refVersion(source.version()).refPath(sourcePath).build(),
            clone);
        assertTrue(clone.isShallow());
        assertEquals(sourcePath, clone.getRefPath());
        assertEquals(source.version(), clone.getRefVersion());
        assertTrue(clone.getRefName().isEmpty());
        assertTrue(clone.getBranchName().isEmpty());
      }
    }
  }

  @Test
  public void testDeepCloneCommitRejected(@TempDir Path tempDir) {
    String sourcePath = tempDir.resolve("clone_source").toString();
    String targetPath = tempDir.resolve("clone_target").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset sourceDataset =
          new TestUtils.SimpleTestDataset(allocator, sourcePath);
      sourceDataset.createEmptyDataset().close();
      try (Dataset source = sourceDataset.write(1, 10);
          Transaction transaction =
              new Transaction.Builder()
                  .readVersion(source.version())
                  .operation(
                      Clone.builder()
                          .shallow(false)
                          .refVersion(source.version())
                          .refPath(sourcePath)
                          .build())
                  .build()) {
        // Committed directly, a deep clone would reference files never copied to the target.
        IllegalArgumentException e =
            assertThrows(
                IllegalArgumentException.class,
                () -> new CommitBuilder(targetPath, allocator).execute(transaction));
        assertTrue(e.getMessage().contains("deep Clone cannot be committed directly"));
      }
    }
  }

  @ParameterizedTest
  @CsvSource({"0, 1", "-1, 4294967295"})
  public void testUpdateBasesRoundTrip(int baseId, long registeredBaseId, @TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("update_bases").toString();
    String basePath = tempDir.resolve("external_base").toString();
    UpdateBases update =
        UpdateBases.builder()
            .newBases(
                Collections.singletonList(
                    new BasePath(baseId, Optional.of("external"), basePath, false)))
            .build();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset();
          Transaction transaction =
              new Transaction.Builder().readVersion(dataset.version()).operation(update).build();
          Dataset committed = new CommitBuilder(dataset).execute(transaction);
          Transaction read = committed.readTransaction().orElseThrow()) {
        UpdateBases operation = assertInstanceOf(UpdateBases.class, read.operation());
        assertEquals(update, operation);
        List<BasePath> bases = committed.getBasePaths();
        assertEquals(1, bases.size());
        assertEquals(registeredBaseId, Integer.toUnsignedLong(bases.get(0).getId()));
        assertEquals("external", bases.get(0).getName().orElseThrow());
        assertEquals(basePath, bases.get(0).getPath());
      }
    }
  }

  @Test
  public void testUpdateMemWalStateRoundTrip(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("update_memwal").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        dataset.initializeMemWal(new InitializeMemWalParams().withUnsharded());
        String dirId = dataset.memWalIndexDetails().orElseThrow().dirId();
        CompactedSsTable sstable = new CompactedSsTable(UUID.randomUUID().toString(), 7);
        try (Transaction transaction =
                new Transaction.Builder()
                    .readVersion(dataset.version())
                    .operation(
                        UpdateMemWalState.builder()
                            .compactedSstables(Collections.singletonList(sstable))
                            .dirId(dirId)
                            .build())
                    .build();
            Dataset committed = new CommitBuilder(dataset).execute(transaction);
            Transaction read = committed.readTransaction().orElseThrow()) {
          UpdateMemWalState operation = assertInstanceOf(UpdateMemWalState.class, read.operation());
          assertEquals(
              UpdateMemWalState.builder()
                  .compactedSstables(Collections.singletonList(sstable))
                  .dirId(dirId)
                  .build(),
              operation);
          assertEquals(1, operation.getCompactedSstables().size());
          assertEquals(sstable.getShardId(), operation.getCompactedSstables().get(0).getShardId());
          assertEquals(7, operation.getCompactedSstables().get(0).getGeneration());
        }
      }
    }
  }

  @Test
  public void testDataOverlayRoundTrip(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("data_overlay").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      try (Dataset dataset = testDataset.write(1, 10)) {
        FragmentMetadata fragment = dataset.getFragments().get(0).metadata();
        DataOverlay.DataOverlayFile overlay =
            DataOverlay.DataOverlayFile.forCommit(
                fragment.getFiles().get(0), DataOverlay.OverlayCoverage.shared(OFFSETS_1_3_5));
        DataOverlay.DataOverlayGroup group =
            new DataOverlay.DataOverlayGroup(fragment.getId(), Collections.singletonList(overlay));
        try (Transaction transaction =
                new Transaction.Builder()
                    .readVersion(dataset.version())
                    .operation(
                        DataOverlay.builder().groups(Collections.singletonList(group)).build())
                    .build();
            Dataset committed = new CommitBuilder(dataset).execute(transaction);
            Transaction read = committed.readTransaction().orElseThrow()) {
          DataOverlay operation = assertInstanceOf(DataOverlay.class, read.operation());
          assertEquals(
              DataOverlay.builder().groups(Collections.singletonList(group)).build(), operation);
          DataOverlay.DataOverlayFile readOverlay =
              operation.getGroups().get(0).getOverlays().get(0);
          assertEquals(fragment.getId(), operation.getGroups().get(0).getFragmentId());
          assertTrue(readOverlay.getCoverage().isShared());
          assertArrayEquals(OFFSETS_1_3_5, readOverlay.getCoverage().getBitmaps().get(0));
          assertEquals(0, readOverlay.getCommittedVersion());
        }
      }
    }
  }

  @Test
  public void testDataOverlayPerFieldCoverageValidation(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("data_overlay_per_field").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      try (Dataset dataset = testDataset.write(1, 10)) {
        FragmentMetadata fragment = dataset.getFragments().get(0).metadata();
        org.lance.fragment.DataFile dataFile = fragment.getFiles().get(0);
        int fieldCount = dataFile.getFields().length;
        assertTrue(fieldCount > 0);

        assertThrows(
            IllegalArgumentException.class,
            () ->
                new DataOverlay.DataOverlayFile(
                    dataFile, DataOverlay.OverlayCoverage.perField(Collections.emptyList()), 0));
        assertThrows(
            IllegalArgumentException.class,
            () ->
                new DataOverlay.DataOverlayFile(
                    dataFile,
                    DataOverlay.OverlayCoverage.perField(
                        Collections.nCopies(fieldCount + 1, OFFSETS_1_3_5)),
                    0));

        DataOverlay.DataOverlayFile overlay =
            new DataOverlay.DataOverlayFile(
                dataFile,
                DataOverlay.OverlayCoverage.perField(
                    Collections.nCopies(fieldCount, OFFSETS_1_3_5)),
                0);
        DataOverlay.DataOverlayGroup group =
            new DataOverlay.DataOverlayGroup(fragment.getId(), Collections.singletonList(overlay));
        try (Transaction transaction =
                new Transaction.Builder()
                    .readVersion(dataset.version())
                    .operation(
                        DataOverlay.builder().groups(Collections.singletonList(group)).build())
                    .build();
            Dataset committed = new CommitBuilder(dataset).execute(transaction);
            Transaction read = committed.readTransaction().orElseThrow()) {
          DataOverlay readOperation = assertInstanceOf(DataOverlay.class, read.operation());
          assertEquals(
              fieldCount,
              readOperation
                  .getGroups()
                  .get(0)
                  .getOverlays()
                  .get(0)
                  .getCoverage()
                  .getBitmaps()
                  .size());
        }
      }
    }
  }

  @Test
  public void testOverwriteInitialBasesAndUpdateFilterRoundTrip(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("overwrite_initial_bases").toString();
    String basePath = tempDir.resolve("initial_base").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Transaction overwrite =
              new Transaction.Builder()
                  .operation(
                      Overwrite.builder()
                          .fragments(Collections.emptyList())
                          .schema(testDataset.getSchema())
                          .initialBases(
                              Collections.singletonList(
                                  new BasePath(0, Optional.of("initial"), basePath, false)))
                          .build())
                  .build();
          Dataset dataset = new CommitBuilder(datasetPath, allocator).execute(overwrite);
          Transaction readOverwrite = dataset.readTransaction().orElseThrow()) {
        Overwrite operation = assertInstanceOf(Overwrite.class, readOverwrite.operation());
        BasePath expectedBasePath = new BasePath(0, Optional.of("initial"), basePath, false);
        BasePath readBasePath = operation.getInitialBases().orElseThrow().get(0);
        assertEquals(expectedBasePath.getId(), readBasePath.getId());
        assertEquals(expectedBasePath.getName(), readBasePath.getName());
        assertEquals(expectedBasePath.getPath(), readBasePath.getPath());
        assertEquals(expectedBasePath.isDatasetRoot(), readBasePath.isDatasetRoot());

        dataset.initializeMemWal(new InitializeMemWalParams().withUnsharded());
        String dirId = dataset.memWalIndexDetails().orElseThrow().dirId();
        KeyExistenceFilter filter = KeyExistenceFilter.exact(new int[] {0}, new long[] {42});
        CompactedSsTable compacted = new CompactedSsTable(UUID.randomUUID().toString(), 8);
        try (Transaction update =
                new Transaction.Builder()
                    .readVersion(dataset.version())
                    .operation(
                        Update.builder()
                            .compactedSstables(Collections.singletonList(compacted))
                            .memWalDirId(dirId)
                            .insertedRowsFilter(filter)
                            .updateMode(Optional.of(Update.UpdateMode.RewriteRows))
                            .build())
                    .build();
            Dataset committed = new CommitBuilder(dataset).execute(update);
            Transaction readUpdate = committed.readTransaction().orElseThrow()) {
          Update updateOperation = assertInstanceOf(Update.class, readUpdate.operation());
          KeyExistenceFilter readFilter = updateOperation.getInsertedRowsFilter().orElseThrow();
          assertArrayEquals(new int[] {0}, readFilter.getFieldIds());
          assertArrayEquals(new long[] {42}, readFilter.getExactKeyHashes());
          assertEquals(Update.UpdateMode.RewriteRows, updateOperation.updateMode().orElseThrow());
          CompactedSsTable readCompacted = updateOperation.getCompactedSstables().get(0);
          assertEquals(compacted.getShardId(), readCompacted.getShardId());
          assertEquals(compacted.getGeneration(), readCompacted.getGeneration());
          assertEquals(Optional.of(dirId), updateOperation.memWalDirId());
        }
      }
    }
  }

  @Test
  public void testUpdateFieldIdsRoundTrip(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("update_field_ids").toString();
    long[] modified = {0, Integer.MAX_VALUE, 0x80000000L, 0xFFFFFFFFL};
    long[] preserved = {0xFFFFFFFFL, 0x80000000L, Integer.MAX_VALUE, 0};
    // Cross the JNI batch boundary with a partial final batch.
    int[] filterFields = new int[16_385];
    Arrays.setAll(filterFields, i -> i);
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset();
          Transaction update =
              new Transaction.Builder()
                  .readVersion(dataset.version())
                  .operation(
                      Update.builder()
                          .insertedRowsFilter(
                              KeyExistenceFilter.exact(filterFields, new long[] {42}))
                          .fieldsModified(modified)
                          .fieldsForPreservingFragBitmap(preserved)
                          .updateMode(Optional.of(Update.UpdateMode.RewriteRows))
                          .build())
                  .build();
          Dataset committed = new CommitBuilder(dataset).execute(update);
          Transaction read = committed.readTransaction().orElseThrow()) {
        Update operation = assertInstanceOf(Update.class, read.operation());
        assertArrayEquals(
            filterFields, operation.getInsertedRowsFilter().orElseThrow().getFieldIds());
        assertArrayEquals(modified, operation.fieldsModified());
        assertArrayEquals(preserved, operation.fieldsForPreservingFragBitmap());
      }
    }
  }

  @Test
  public void testBloomFilterRoundTripAndValidation(@TempDir Path tempDir) {
    byte[] bitmap = new byte[32];
    bitmap[0] = 1;
    KeyExistenceFilter filter =
        KeyExistenceFilter.bloom(new int[] {0}, bitmap, bitmap.length * Byte.SIZE, 8192, 0.00057);

    assertThrows(
        IllegalArgumentException.class,
        () -> KeyExistenceFilter.bloom(new int[] {0}, bitmap, 0, 8192, 0.00057));
    assertThrows(
        IllegalArgumentException.class,
        () -> KeyExistenceFilter.bloom(new int[] {0}, bitmap, 8, 8192, 0.00057));
    assertThrows(
        IllegalArgumentException.class,
        () ->
            KeyExistenceFilter.bloom(new int[] {0}, bitmap, bitmap.length * Byte.SIZE, 0, 0.00057));
    for (double probability : Arrays.asList(0.0, 1.0, Double.NaN, Double.POSITIVE_INFINITY)) {
      assertThrows(
          IllegalArgumentException.class,
          () ->
              KeyExistenceFilter.bloom(
                  new int[] {0}, bitmap, bitmap.length * Byte.SIZE, 8192, probability));
    }

    String datasetPath = tempDir.resolve("bloom_filter").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset();
          Transaction update =
              new Transaction.Builder()
                  .readVersion(dataset.version())
                  .operation(
                      Update.builder()
                          .insertedRowsFilter(filter)
                          .updateMode(Optional.of(Update.UpdateMode.RewriteRows))
                          .build())
                  .build();
          Dataset committed = new CommitBuilder(dataset).execute(update);
          Transaction read = committed.readTransaction().orElseThrow()) {
        assertEquals(
            filter,
            assertInstanceOf(Update.class, read.operation()).getInsertedRowsFilter().orElseThrow());
      }
    }
  }

  @Test
  public void testCompatibilityAccessorsAndConstructor() throws Exception {
    Overwrite.class.getDeclaredConstructor(List.class, Schema.class, Map.class);
    assertTrue(
        Arrays.stream(Introspector.getBeanInfo(Overwrite.class).getPropertyDescriptors())
            .anyMatch(property -> property.getName().equals("initialBases")));
    assertTrue(
        Arrays.stream(Introspector.getBeanInfo(Update.class).getPropertyDescriptors())
            .anyMatch(property -> property.getName().equals("compactedSstables")));
    assertTrue(
        Arrays.stream(Introspector.getBeanInfo(Update.class).getPropertyDescriptors())
            .anyMatch(property -> property.getName().equals("insertedRowsFilter")));
    assertTrue(Update.builder().build().updateMode().isEmpty());
    assertThrows(
        NullPointerException.class, () -> Update.builder().compactedSstables(null).build());
    Overwrite emptyOverwrite =
        Overwrite.builder()
            .fragments(Collections.emptyList())
            .schema(new Schema(Collections.emptyList()))
            .configUpsertValues(Collections.emptyMap())
            .initialBases(Collections.emptyList())
            .build();
    assertTrue(emptyOverwrite.configUpsertValues().isEmpty());
    assertTrue(emptyOverwrite.getInitialBases().isPresent());
    assertTrue(emptyOverwrite.getInitialBases().orElseThrow().isEmpty());
  }

  @Test
  public void testUnrepresentableEmptyUpdateModeAndExplicitEmptyInitialBasesAreRejected(
      @TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("unrepresentable_optionals").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        assertInvalidOperation(
            dataset, Update.builder().build(), "update.updateMode must be specified");

        Overwrite overwrite =
            Overwrite.builder()
                .fragments(Collections.emptyList())
                .schema(testDataset.getSchema())
                .initialBases(Collections.emptyList())
                .build();
        assertTrue(overwrite.getInitialBases().isPresent());
        try (Transaction transaction =
            new Transaction.Builder().readVersion(dataset.version()).operation(overwrite).build()) {
          IllegalArgumentException error =
              assertThrows(
                  IllegalArgumentException.class,
                  () -> new CommitBuilder(dataset).execute(transaction));
          assertTrue(error.getMessage().contains("register new bases"));
        }
      }
    }
  }

  @Test
  public void testIndexSizeMustBeRepresentable(@TempDir Path tempDir) {
    Index empty = indexMetadata("empty", 0L, Collections.emptyList());
    assertTrue(empty.getSizeBytes().isEmpty());
    assertTrue(empty.getFiles().isEmpty());
    Index consistent =
        indexMetadata(
            "consistent",
            30L,
            Arrays.asList(new IndexFile("a.idx", 10), new IndexFile("b.idx", 20)));
    assertEquals(30L, consistent.getSizeBytes().orElseThrow());
    assertEquals(2, consistent.getFiles().orElseThrow().size());
    Index derived =
        indexMetadata(
            "derived",
            null,
            Arrays.asList(new IndexFile("derived-a.idx", 10), new IndexFile("derived-b.idx", 20)));
    assertEquals(30L, derived.getSizeBytes().orElseThrow());

    String datasetPath = tempDir.resolve("index_files").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset();
          Transaction missingFiles =
              new Transaction.Builder()
                  .readVersion(dataset.version())
                  .operation(
                      CreateIndex.builder()
                          .withNewIndices(
                              Collections.singletonList(indexMetadata("missing", 10L, null)))
                          .build())
                  .build()) {
        IllegalArgumentException error =
            assertThrows(
                IllegalArgumentException.class,
                () -> new CommitBuilder(dataset).execute(missingFiles));
        assertTrue(error.getMessage().contains("without files"));
      }

      try (Dataset dataset = Dataset.open(datasetPath, allocator);
          Transaction mismatch =
              new Transaction.Builder()
                  .readVersion(dataset.version())
                  .operation(
                      CreateIndex.builder()
                          .withNewIndices(
                              Collections.singletonList(
                                  indexMetadata(
                                      "mismatch",
                                      11L,
                                      Collections.singletonList(new IndexFile("c.idx", 10)))))
                          .build())
                  .build()) {
        IllegalArgumentException error =
            assertThrows(
                IllegalArgumentException.class, () -> new CommitBuilder(dataset).execute(mismatch));
        assertTrue(error.getMessage().contains("does not match"));
      }

      try (Dataset dataset = Dataset.open(datasetPath, allocator)) {
        for (List<IndexFile> files :
            Arrays.asList(
                Arrays.asList(
                    new IndexFile("large-a.idx", Long.MAX_VALUE), new IndexFile("large-b.idx", 1)),
                Arrays.asList(
                    new IndexFile("overflow-a.idx", Long.MAX_VALUE),
                    new IndexFile("overflow-b.idx", Long.MAX_VALUE),
                    new IndexFile("overflow-c.idx", Long.MAX_VALUE)))) {
          IllegalArgumentException error =
              assertThrows(
                  IllegalArgumentException.class, () -> indexMetadata("too-large", null, files));
          assertTrue(error.getMessage().contains("cannot be represented"));
        }
      }
    }
  }

  private static Map<String, String> clusteringMetadata() {
    Map<String, String> metadata = new HashMap<>();
    metadata.put("org.example.cluster.bucket", "3");
    metadata.put("org.example.unknown", "  opaque value: 東京  ");
    metadata.put("org.example.empty", "");
    return metadata;
  }

  private static FragmentMetadata withClusteringMetadata(
      FragmentMetadata fragment, Long clusteringId, Map<String, String> metadata) {
    return new FragmentMetadata(
        fragment.getId(),
        fragment.getFiles(),
        fragment.getPhysicalRows(),
        fragment.getDeletionFile(),
        fragment.getRowIdMeta(),
        fragment.getCreatedAtVersionMeta(),
        fragment.getLastUpdatedAtVersionMeta(),
        fragment.getReferencedLanceFiles(),
        clusteringId,
        metadata);
  }

  @Test
  public void testFragmentClusteringMetadataTransportRoundTrip(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("fragment_clustering_metadata").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        FragmentMetadata written = testDataset.createNewFragment(10);
        // Old-style construction leaves both fields unset.
        assertNull(written.getClusteringId());
        assertTrue(written.getMetadata().isEmpty());

        Map<String, String> metadata = clusteringMetadata();
        // Java -> Rust: a populated map crosses the binding into the commit.
        try (Transaction append =
            new Transaction.Builder()
                .readVersion(dataset.version())
                .operation(
                    Append.builder()
                        .fragments(
                            Collections.singletonList(
                                withClusteringMetadata(written, null, metadata)))
                        .build())
                .build()) {
          try (Dataset committed = new CommitBuilder(dataset).execute(append)) {
            // Rust -> Java: the manifest's fragment comes back with the map.
            FragmentMetadata stored = committed.getFragments().get(0).metadata();
            assertEquals(metadata, stored.getMetadata());
            assertNull(stored.getClusteringId());
            try (Transaction read = committed.readTransaction().orElseThrow()) {
              Append operation = assertInstanceOf(Append.class, read.operation());
              assertEquals(metadata, operation.fragments().get(0).getMetadata());
            }

            // Rust -> Java -> Rust on the SAME fragment: an update post-image
            // built from the exported object keeps every entry.
            try (Transaction update =
                new Transaction.Builder()
                    .readVersion(committed.version())
                    .operation(
                        Update.builder()
                            .updatedFragments(Collections.singletonList(stored))
                            .updateMode(Optional.of(Update.UpdateMode.RewriteRows))
                            .build())
                    .build()) {
              try (Dataset updated = new CommitBuilder(committed).execute(update)) {
                FragmentMetadata kept = updated.getFragments().get(0).metadata();
                assertEquals(stored.getId(), kept.getId());
                assertEquals(metadata, kept.getMetadata());
                assertNull(kept.getClusteringId());
              }
            }
          }
        }
      }
    }
  }

  @Test
  public void testFragmentClusteringIdCrossesBindingWithFullRange(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("fragment_clustering_id").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        FragmentMetadata written = testDataset.createNewFragment(10);

        // No definition exists in this manifest, so validation names the id it
        // received: the proof that the top of the u32 range crossed intact.
        long maxU32 = 0xFFFFFFFFL;
        try (Transaction undefined =
            new Transaction.Builder()
                .readVersion(dataset.version())
                .operation(
                    Append.builder()
                        .fragments(
                            Collections.singletonList(
                                withClusteringMetadata(written, maxU32, Collections.emptyMap())))
                        .build())
                .build()) {
          IllegalArgumentException error =
              assertThrows(
                  IllegalArgumentException.class,
                  () -> new CommitBuilder(dataset).execute(undefined));
          assertTrue(
              error.getMessage().contains("references clustering definition 4294967295"),
              error.getMessage());
        }

        // Beyond the format's id range the binding refuses before any commit.
        try (Transaction tooLarge =
            new Transaction.Builder()
                .readVersion(dataset.version())
                .operation(
                    Append.builder()
                        .fragments(
                            Collections.singletonList(
                                withClusteringMetadata(written, 1L << 32, Collections.emptyMap())))
                        .build())
                .build()) {
          IllegalArgumentException error =
              assertThrows(
                  IllegalArgumentException.class,
                  () -> new CommitBuilder(dataset).execute(tooLarge));
          assertTrue(
              error.getMessage().contains("outside the unsigned 32-bit range"), error.getMessage());
        }
      }
    }
  }

  private static Index withClusteringMetadata(
      Index index, Long clusteringId, Map<String, String> metadata) {
    return Index.builder()
        .uuid(index.uuid())
        .fields(index.fields())
        .coveringFields(index.coveringFields())
        .name(index.name())
        .datasetVersion(index.datasetVersion())
        .fragments(index.fragments().orElse(null))
        .indexDetails(index.indexDetails().orElse(null))
        .indexVersion(index.indexVersion())
        .createdAt(index.createdAt().orElse(null))
        .baseId(index.baseId().orElse(null))
        .sizeBytes(index.getSizeBytes().orElse(null))
        .files(index.getFiles().orElse(null))
        .indexType(index.indexType())
        .clusteringId(clusteringId)
        .metadata(metadata)
        .build();
  }

  @Test
  public void testIndexClusteringMetadataTransportRoundTrip(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("index_clustering_metadata").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset ignored = testDataset.createEmptyDataset();
          Dataset dataset = testDataset.write(1, 10)) {
        IndexParams indexParams =
            IndexParams.builder().setScalarIndexParams(ScalarIndexParams.create("btree")).build();
        dataset.createIndex(
            Collections.singletonList("id"),
            IndexType.BTREE,
            Optional.of("id_idx"),
            indexParams,
            true);
        // Builder defaults leave both fields unset.
        assertTrue(indexMetadata("plain", null, null).clusteringId().isEmpty());
        assertTrue(indexMetadata("plain", null, null).metadata().isEmpty());

        // Rust -> Java: the segment the index build committed.
        Index original;
        try (Transaction read = dataset.readTransaction().orElseThrow()) {
          CreateIndex created = assertInstanceOf(CreateIndex.class, read.operation());
          original = created.getNewIndices().get(0);
        }
        assertTrue(original.metadata().isEmpty());

        Map<String, String> metadata = clusteringMetadata();
        // Java -> Rust: replace the same segment, now carrying a map.
        try (Transaction stamp =
            new Transaction.Builder()
                .readVersion(dataset.version())
                .operation(
                    CreateIndex.builder()
                        .withNewIndices(
                            Collections.singletonList(
                                withClusteringMetadata(original, null, metadata)))
                        .withRemovedIndices(Collections.singletonList(original))
                        .build())
                .build()) {
          try (Dataset stamped = new CommitBuilder(dataset).execute(stamp)) {
            // Rust -> Java through the transaction file ...
            try (Transaction read = stamped.readTransaction().orElseThrow()) {
              CreateIndex op = assertInstanceOf(CreateIndex.class, read.operation());
              assertEquals(metadata, op.getNewIndices().get(0).metadata());
              assertTrue(op.getNewIndices().get(0).clusteringId().isEmpty());
            }
            // ... and through the manifest's index section.
            Index described = stamped.describeIndices().get(0).getMetadata().get(0);
            assertEquals(original.uuid(), described.uuid());
            assertEquals(metadata, described.metadata());

            // A reference to a definition the manifest lacks is rejected with the
            // id the binding delivered, at the top of the u32 range.
            try (Transaction undefined =
                new Transaction.Builder()
                    .readVersion(stamped.version())
                    .operation(
                        CreateIndex.builder()
                            .withNewIndices(
                                Collections.singletonList(
                                    withClusteringMetadata(described, 0xFFFFFFFFL, metadata)))
                            .withRemovedIndices(Collections.singletonList(described))
                            .build())
                    .build()) {
              IllegalArgumentException error =
                  assertThrows(
                      IllegalArgumentException.class,
                      () -> new CommitBuilder(stamped).execute(undefined));
              assertTrue(
                  error.getMessage().contains("references clustering definition 4294967295"),
                  error.getMessage());
            }
          }
        }
      }
    }
  }

  private static Index indexMetadata(String name, Long sizeBytes, List<IndexFile> files) {
    return Index.builder()
        .uuid(UUID.randomUUID())
        .fields(Collections.singletonList(0))
        .coveringFields(Collections.emptyList())
        .name(name)
        .datasetVersion(1)
        .indexVersion(0)
        .sizeBytes(sizeBytes)
        .files(files)
        .indexType(IndexType.BTREE)
        .build();
  }

  @Test
  public void testInvalidUnsignedTransactionFieldsAreRejected(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("invalid_unsigned_fields").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset()) {
        try (Transaction transaction =
            new Transaction.Builder().readVersion(-1).operation(Update.builder().build()).build()) {
          IllegalArgumentException error =
              assertThrows(
                  IllegalArgumentException.class,
                  () -> new CommitBuilder(dataset).execute(transaction));
          assertTrue(error.getMessage().contains("transaction.readVersion"));
        }

        for (long invalid : new long[] {-1, 1L << 32}) {
          for (boolean preserving : new boolean[] {false, true}) {
            Update.Builder update = Update.builder();
            if (preserving) {
              update.fieldsForPreservingFragBitmap(new long[] {invalid});
            } else {
              update.fieldsModified(new long[] {invalid});
            }
            try (Transaction transaction =
                new Transaction.Builder()
                    .readVersion(dataset.version())
                    .operation(update.build())
                    .build()) {
              IllegalArgumentException error =
                  assertThrows(
                      IllegalArgumentException.class,
                      () -> new CommitBuilder(dataset).execute(transaction));
              assertTrue(error.getMessage().contains("[0]"));
            }
          }
        }

        org.lance.fragment.DataFile dataFile =
            new org.lance.fragment.DataFile("overlay", new int[0], new int[0], 2, 1, 0L, null);
        DataOverlay.DataOverlayGroup invalidGroup =
            new DataOverlay.DataOverlayGroup(
                -1,
                Collections.singletonList(
                    new DataOverlay.DataOverlayFile(
                        dataFile, DataOverlay.OverlayCoverage.shared(OFFSETS_1_3_5), 0)));
        try (Transaction transaction =
            new Transaction.Builder()
                .readVersion(dataset.version())
                .operation(
                    DataOverlay.builder().groups(Collections.singletonList(invalidGroup)).build())
                .build()) {
          IllegalArgumentException error =
              assertThrows(
                  IllegalArgumentException.class,
                  () -> new CommitBuilder(dataset).execute(transaction));
          assertTrue(error.getMessage().contains("dataOverlay.fragmentId"));
        }

        // An erased List can contain an Integer. Its longValue must still be validated
        // with the original position, even in the second batch.
        List<Number> ids = new ArrayList<>(Collections.nCopies(16_384, 0L));
        ids.add(-1);
        @SuppressWarnings("unchecked")
        List<Long> erasedIds = (List<Long>) (List<?>) ids;
        assertInvalidOperation(
            dataset,
            Delete.builder().deletedFragmentIds(erasedIds).build(),
            "delete.deletedFragmentIds[16384]");
        assertInvalidOperation(
            dataset,
            Update.builder().removedFragmentIds(Collections.singletonList(-1L)).build(),
            "update.removedFragmentIds[0]");
        assertInvalidOperation(
            dataset,
            Update.builder()
                .updatedFragmentOffsets(Collections.singletonMap(-1L, OFFSETS_1_3_5))
                .updateMode(Optional.of(Update.UpdateMode.RewriteColumns))
                .build(),
            "updatedFragmentOffsets.fragmentId");
        assertInvalidOperation(dataset, Restore.builder().version(-1).build(), "restore.version");
        assertInvalidOperation(
            dataset,
            ReserveFragments.builder().numFragments(-1).build(),
            "reserveFragments.numFragments");
        assertInvalidOperation(
            dataset,
            DataReplacement.builder()
                .replacements(
                    Collections.singletonList(
                        new DataReplacement.DataReplacementGroup(-1, dataFile)))
                .build(),
            "dataReplacement.fragmentId");
        assertInvalidOperation(
            dataset,
            CreateIndex.builder()
                .withNewIndices(
                    Collections.singletonList(
                        Index.builder()
                            .uuid(UUID.randomUUID())
                            .fields(Collections.singletonList(0))
                            .coveringFields(Collections.emptyList())
                            .name("negative-version")
                            .datasetVersion(-1)
                            .indexVersion(0)
                            .indexType(IndexType.BTREE)
                            .build()))
                .build(),
            "index.datasetVersion");
        assertInvalidOperation(
            dataset,
            CreateIndex.builder()
                .withNewIndices(
                    Collections.singletonList(
                        Index.builder()
                            .uuid(UUID.randomUUID())
                            .fields(Collections.singletonList(0))
                            .coveringFields(Collections.emptyList())
                            .name("negative-fragment")
                            .datasetVersion(1)
                            .fragments(Collections.singletonList(-1))
                            .indexVersion(0)
                            .indexType(IndexType.BTREE)
                            .build()))
                .build(),
            "index.fragments[0]");
      }
    }
  }

  private static void assertInvalidOperation(
      Dataset dataset, Operation operation, String expectedMessage) {
    try (Transaction transaction =
        new Transaction.Builder().readVersion(dataset.version()).operation(operation).build()) {
      IllegalArgumentException error =
          assertThrows(
              IllegalArgumentException.class,
              () -> new CommitBuilder(dataset).execute(transaction));
      assertTrue(error.getMessage().contains(expectedMessage), error.getMessage());
    }
  }

  @Test
  public void testUnknownOperationReturnsDiagnosticError(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("unknown_operation").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      try (Dataset dataset = testDataset.createEmptyDataset();
          Transaction transaction =
              new Transaction.Builder()
                  .readVersion(dataset.version())
                  .operation(() -> "FutureOperation")
                  .build()) {
        IllegalArgumentException error =
            assertThrows(
                IllegalArgumentException.class,
                () -> new CommitBuilder(dataset).execute(transaction));
        assertTrue(error.getMessage().contains("FutureOperation"));
      }
    }
  }

  @Test
  public void testRewrittenIndexFilesModelPreservesAbsentAndEmpty() {
    UUID oldId = UUID.randomUUID();
    UUID newId = UUID.randomUUID();
    RewrittenIndex absent =
        RewrittenIndex.builder()
            .oldId(oldId)
            .newId(newId)
            .newIndexDetailsTypeUrl("type.googleapis.com/lance.index.BTreeIndexDetails")
            .newIndexDetailsValue(new byte[0])
            .newIndexVersion(1)
            .build();
    RewrittenIndex empty =
        RewrittenIndex.builder()
            .oldId(oldId)
            .newId(newId)
            .newIndexDetailsTypeUrl("type.googleapis.com/lance.index.BTreeIndexDetails")
            .newIndexDetailsValue(new byte[0])
            .newIndexVersion(1)
            .newIndexFiles(Collections.emptyList())
            .build();
    RewrittenIndex populated =
        RewrittenIndex.builder()
            .oldId(oldId)
            .newId(newId)
            .newIndexDetailsTypeUrl("type.googleapis.com/lance.index.BTreeIndexDetails")
            .newIndexDetailsValue(new byte[0])
            .newIndexVersion(1)
            .newIndexFiles(Collections.singletonList(new IndexFile("index.idx", 123)))
            .build();

    assertTrue(absent.getNewIndexFiles().isEmpty());
    assertTrue(empty.getNewIndexFiles().isEmpty());
    assertEquals(123, populated.getNewIndexFiles().orElseThrow().get(0).getSizeBytes());
  }

  @Test
  public void testRewrittenIndexFilesRoundTrip(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("rewritten_index_files").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      testDataset.createEmptyDataset().close();
      try (Dataset dataset = testDataset.write(1, 10)) {
        ScalarIndexParams scalarParams = ScalarIndexParams.create("btree", "{}");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(scalarParams).build();
        dataset.createIndex(
            IndexOptions.builder(Collections.singletonList("id"), IndexType.BTREE, indexParams)
                .withIndexName("btree_id")
                .build());
        Index oldIndex = dataset.getIndexes().get(0);
        IndexFile indexFile = new IndexFile("index.idx", 123);
        RewrittenIndex rewrittenIndex =
            RewrittenIndex.builder()
                .oldId(oldIndex.uuid())
                .newId(UUID.randomUUID())
                .newIndexDetailsTypeUrl("type.googleapis.com/lance.index.BTreeIndexDetails")
                .newIndexDetailsValue(new byte[0])
                .newIndexVersion(oldIndex.indexVersion())
                .newIndexFiles(Collections.singletonList(indexFile))
                .build();
        try (Transaction transaction =
                new Transaction.Builder()
                    .readVersion(dataset.version())
                    .operation(
                        Rewrite.builder()
                            .rewrittenIndices(Collections.singletonList(rewrittenIndex))
                            .build())
                    .build();
            Dataset committed = new CommitBuilder(dataset).execute(transaction);
            Transaction read = committed.readTransaction().orElseThrow()) {
          Rewrite operation = assertInstanceOf(Rewrite.class, read.operation());
          IndexFile readFile =
              operation.rewrittenIndices().get(0).getNewIndexFiles().orElseThrow().get(0);
          assertEquals("index.idx", readFile.getPath());
          assertEquals(123, readFile.getSizeBytes());
        }
      }
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"Overwrite", "Merge", "Project"})
  public void testReuseSchemaOperationAcrossCommits(String opName, @TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("reuse_" + opName).toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      Schema schema = testDataset.getSchema();
      try (Dataset ignored = testDataset.createEmptyDataset()) {}
      try (Dataset initial = testDataset.write(1, 5)) {
        SchemaOperation op;
        if ("Overwrite".equals(opName)) {
          op =
              Overwrite.builder()
                  .fragments(Collections.singletonList(testDataset.createNewFragment(5)))
                  .schema(schema)
                  .build();
        } else if ("Merge".equals(opName)) {
          op =
              Merge.builder()
                  .fragments(Collections.singletonList(initial.getFragments().get(0).metadata()))
                  .schema(schema)
                  .build();
        } else {
          Schema reversed =
              new Schema(Arrays.asList(schema.getFields().get(1), schema.getFields().get(0)));
          op = Project.builder().schema(reversed).build();
        }

        // firstTx stays open, as when a caller retries before cleaning up.
        Transaction firstTx =
            new Transaction.Builder().readVersion(initial.version()).operation(op).build();
        try (Dataset v3 = new CommitBuilder(initial).execute(firstTx);
            Transaction secondTx =
                new Transaction.Builder().readVersion(v3.version()).operation(op).build();
            Dataset v4 = new CommitBuilder(v3).execute(secondTx)) {
          assertEquals(3, v3.version());
          assertEquals(4, v4.version());
          assertEquals(5, v4.countRows());
          assertEquals(op.schema(), v4.getSchema());
        }
      }
      assertEquals(0, allocator.getAllocatedMemory());
    }
  }

  @Test
  public void testFailedSchemaOperationCommitAndRetry(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("failed_schema_operation_retry").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      Schema schema = testDataset.getSchema();
      try (Dataset v1 = testDataset.createEmptyDataset()) {
        try (Transaction advanceTx =
                new Transaction.Builder()
                    .readVersion(v1.version())
                    .operation(
                        Overwrite.builder()
                            .fragments(Collections.singletonList(testDataset.createNewFragment(5)))
                            .schema(schema)
                            .build())
                    .build();
            Dataset v2 = new CommitBuilder(v1).execute(advanceTx)) {
          assertEquals(2, v2.version());
        }

        Overwrite overwrite =
            Overwrite.builder()
                .fragments(Collections.singletonList(testDataset.createNewFragment(10)))
                .schema(schema)
                .build();

        // Fail before native takes the schema, which the caller has already exported.
        overwrite.exportSchema(allocator);
        try (Transaction invalidTx =
            new Transaction.Builder().readVersion(v1.version()).operation(overwrite).build()) {
          assertThrows(
              IllegalArgumentException.class,
              () ->
                  new CommitBuilder(v1).storageFormat("invalid_format").execute(invalidTx).close());
        }

        // Fail after native takes the schema (stale readVersion), close tx, then retry on latest.
        try (Transaction staleTx =
            new Transaction.Builder().readVersion(v1.version()).operation(overwrite).build()) {
          RuntimeException conflict =
              assertThrows(
                  RuntimeException.class, () -> new CommitBuilder(v1).execute(staleTx).close());
          assertTrue(
              conflict.getMessage().contains("Retryable commit conflict"), conflict.getMessage());
        }

        v1.checkoutLatest();
        try (Transaction retryTx =
                new Transaction.Builder().readVersion(v1.version()).operation(overwrite).build();
            Dataset committed = new CommitBuilder(v1).execute(retryTx)) {
          assertEquals(3, committed.version());
          assertEquals(10, committed.countRows());
          assertEquals(schema, committed.getSchema());
        }
      }
      assertEquals(0, allocator.getAllocatedMemory());
    }
  }

  private static Stream<Function<Boolean, Operation>> operationEqualityCases() {
    UUID u1 = UUID.fromString("00000000-0000-0000-0000-000000000001");
    Supplier<DataFile> df = () -> new DataFile("a", new int[] {0}, new int[] {0}, 2, 1, 64L, null);
    Function<Boolean, List<FragmentMetadata>> fl =
        d -> List.of(new FragmentMetadata(d ? 1 : 0, List.of(df.get()), 5L, null, null));
    Supplier<Schema> sc = () -> new Schema(List.of(), Map.of("k", "v"));
    Function<Boolean, List<BasePath>> bp =
        d -> List.of(new BasePath(d ? 2 : 1, Optional.of("b"), "/b", false));
    Supplier<List<CompactedSsTable>> sst = () -> List.of(new CompactedSsTable(u1.toString(), 3));
    Supplier<Index> idx = () -> Index.builder().uuid(u1).fields(List.of(0)).name("i").build();
    Supplier<DataOverlay.DataOverlayGroup> og =
        () -> new DataOverlay.DataOverlayGroup(0, List.of());
    Function<Boolean, UpdateMap> um =
        d -> UpdateMap.builder().updates(Collections.singletonMap("k", null)).replace(d).build();
    Function<Boolean, Map<Long, byte[]>> off = d -> Collections.singletonMap(d ? 2L : 1L, null);
    return Stream.of(
        d -> Append.builder().fragments(fl.apply(d)).build(),
        d -> Clone.builder().shallow(!d).refVersion(1).refPath("/p").build(),
        d -> CreateIndex.builder().withNewIndices(d ? List.of() : List.of(idx.get())).build(),
        d -> DataOverlay.builder().groups(d ? List.of() : List.of(og.get())).build(),
        d -> DataReplacement.builder().replacements(List.of()).dataChange(!d).build(),
        d -> Delete.builder().updatedFragments(fl.apply(false)).predicate(d ? "b" : "a").build(),
        d -> Merge.builder().fragments(fl.apply(d)).schema(sc.get()).build(),
        d -> Overwrite.builder().schema(sc.get()).initialBases(bp.apply(d)).build(),
        d -> Project.builder().schema(sc.get()).preservesNullability(!d).build(),
        d -> ReserveFragments.builder().numFragments(d ? 4 : 3).build(),
        d -> Restore.builder().version(d ? 3 : 2).build(),
        d -> Rewrite.builder().fragReuseIndex(d ? null : idx.get()).build(),
        d -> Update.builder().fieldsModified(new long[] {d ? 2 : 1}).build(),
        d -> Update.builder().updatedFragmentOffsets(off.apply(d)).build(),
        d -> UpdateBases.builder().newBases(bp.apply(d)).build(),
        d -> UpdateConfig.builder().configUpdates(um.apply(d)).build(),
        d -> UpdateMemWalState.builder().compactedSstables(sst.get()).dirId(d ? "b" : "a").build());
  }

  private static void assertEqHash(Object a, Object b, Object diff) {
    assertEquals(a, b);
    assertEquals(a.hashCode(), b.hashCode());
    assertTrue(new HashSet<>(List.of(a)).contains(b));
    assertNotEquals(a, diff);
  }

  @ParameterizedTest
  @MethodSource("operationEqualityCases")
  public void testOperationEqualsAndHashCode(Function<Boolean, Operation> build) {
    Operation a = build.apply(false), b = build.apply(false), diff = build.apply(true);
    assertEqHash(a, b, diff);
    Function<Operation, Transaction> tx =
        o -> new Transaction.Builder().uuid("u").operation(o).build();
    assertEqHash(tx.apply(a), tx.apply(b), tx.apply(diff));
  }

  @Test
  public void testReadTransactionEqualsAndHashCode(@TempDir Path tempDir) {
    String path = tempDir.resolve("read_tx_eq").toString();
    var bases = List.of(new BasePath(0, Optional.of("b"), tempDir.resolve("b").toString(), false));
    try (RootAllocator alloc = new RootAllocator(Long.MAX_VALUE)) {
      var td = new TestUtils.SimpleTestDataset(alloc, path);
      var cfg = new HashMap<>(Map.of("k1", "v1"));
      cfg.put("k2", null);
      var um = UpdateMap.builder().updates(cfg).build();
      var s = td.getSchema();
      var ov = Overwrite.builder().fragments(List.of()).schema(s).initialBases(bases).build();
      var uc = UpdateConfig.builder().configUpdates(um).fieldMetadataUpdates(Map.of(0, um)).build();
      var ap = Append.builder().fragments(List.of(td.createNewFragment(2))).build();
      try (var tOv = new Transaction(0, ov);
          Dataset v1 = new CommitBuilder(path, alloc).execute(tOv);
          var tUc = new Transaction(1, uc);
          Dataset v2 = new CommitBuilder(v1).execute(tUc);
          var tAp = new Transaction(2, ap);
          Dataset v3 = new CommitBuilder(v2).execute(tAp)) {
        for (Dataset ds : List.of(v1, v2, v3)) {
          try (var t1 = ds.readTransaction().orElseThrow();
              var t2 = ds.readTransaction().orElseThrow()) {
            assertEqHash(t1, t2, null);
          }
        }
      }
    }
  }
}
