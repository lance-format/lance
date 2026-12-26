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

import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexType;
import org.lance.index.scalar.ScalarIndexParams;
import org.lance.memwal.CompactedSsTable;
import org.lance.memwal.InitializeMemWalParams;
import org.lance.merge.MergeInsertAnalysis;
import org.lance.merge.MergeInsertParams;
import org.lance.merge.MergeInsertResult;
import org.lance.merge.UncommittedMergeInsertResult;
import org.lance.operation.Update;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.TreeMap;
import java.util.UUID;

public class MergeInsertTest {
  private static final Schema WIDE_SCHEMA =
      new Schema(
          Arrays.asList(
              Field.nullable("id", new ArrowType.Int(32, true)),
              Field.nullable("name", new ArrowType.Utf8()),
              Field.nullable("score", new ArrowType.Int(32, true))));

  /** {@link #WIDE_SCHEMA} minus "score", so a source over it is a partial-schema update. */
  private static final Schema PARTIAL_SOURCE_SCHEMA =
      new Schema(
          Arrays.asList(
              Field.nullable("id", new ArrowType.Int(32, true)),
              Field.nullable("name", new ArrowType.Utf8())));

  /** {@link #createWideDataset()} after the rows with id 1 and 4 are renamed. */
  private static final String WIDE_AFTER_UPDATE =
      "{0=Person 0/0, 1=Updated 1/10, 2=Person 2/20, 3=Person 3/30, 4=Updated 4/40, 5=Person 5/50}";

  @TempDir private Path tempDir;
  private RootAllocator allocator;
  private TestUtils.SimpleTestDataset testDataset;
  private Dataset dataset;

  @BeforeEach
  public void setup() {
    String datasetPath = tempDir.resolve(UUID.randomUUID().toString()).toString();
    allocator = new RootAllocator(Long.MAX_VALUE);
    testDataset = new TestUtils.SimpleTestDataset(allocator, datasetPath);
    testDataset.createEmptyDataset().close();
    dataset = testDataset.write(1, 5);
  }

  @AfterEach
  public void tearDown() {
    dataset.close();
    allocator.close();
  }

  @ParameterizedTest
  @EnumSource(DataStorageVersion.class)
  public void testWhenNotMatchedInsertAll(DataStorageVersion version) throws Exception {
    // Test insert all unmatched source rows

    try (VectorSchemaRoot source = buildSource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertParams params =
            new MergeInsertParams(Collections.singletonList("id")).withDataStorageVersion(version);
        if (version == DataStorageVersion.LEGACY) {
          IllegalArgumentException error =
              Assertions.assertThrows(
                  IllegalArgumentException.class, () -> dataset.mergeInsert(params, sourceStream));
          Assertions.assertTrue(error.getMessage().contains("V1 and V2"));
          return;
        }
        String exactVersion =
            version == DataStorageVersion.STABLE
                ? "2.2"
                : version == DataStorageVersion.NEXT ? "2.3" : version.toRustString();
        MergeInsertResult result = dataset.mergeInsert(params, sourceStream);

        Assertions.assertTrue(
            result.dataset().getFragments().stream()
                .filter(
                    fragment ->
                        fragment.metadata().getId()
                            != dataset.getFragments().get(0).metadata().getId())
                .flatMap(fragment -> fragment.metadata().getFiles().stream())
                .allMatch(
                    file ->
                        exactVersion.equals(
                            file.getFileMajorVersion() + "." + file.getFileMinorVersion())));

        Assertions.assertEquals(
            "{0=Person 0, 1=Person 1, 2=Person 2, 3=Person 3, 4=Person 4, 7=Source 7, 8=Source 8, 9=Source 9}",
            readAll(result.dataset()).toString());
      }
    }
  }

  @Test
  public void testWhenNotMatchedDoNothing() throws Exception {
    // Test ignore unmatched source rows

    try (VectorSchemaRoot source = buildSource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedUpdateAll()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing),
                sourceStream);

        Assertions.assertEquals(
            "{0=Source 0, 1=Source 1, 2=Source 2, 3=Person 3, 4=Person 4}",
            readAll(result.dataset()).toString());
      }
    }
  }

  @Test
  public void testWhenMatchedUpdateIf() throws Exception {
    // Test update matched rows if expression is true

    try (VectorSchemaRoot source = buildSource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedUpdateIf("target.name = 'Person 0' or target.name = 'Person 1'")
                    .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing),
                sourceStream);

        Assertions.assertEquals(
            "{0=Source 0, 1=Source 1, 2=Person 2, 3=Person 3, 4=Person 4}",
            readAll(result.dataset()).toString());
      }
    }
  }

  @Test
  public void testWhenNotMatchedBySourceDelete() throws Exception {
    // Test delete target rows which are not matched with source.

    try (VectorSchemaRoot source = buildSource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withNotMatchedBySourceDelete()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing),
                sourceStream);

        Assertions.assertEquals(
            "{0=Person 0, 1=Person 1, 2=Person 2}", readAll(result.dataset()).toString());
      }
    }
  }

  @Test
  public void testWhenNotMatchedBySourceDeleteIf() throws Exception {
    // Test delete target rows which are not matched with source if expression is true

    try (VectorSchemaRoot source = buildSource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withNotMatchedBySourceDeleteIf("name = 'Person 3'")
                    .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing),
                sourceStream);

        Assertions.assertEquals(
            "{0=Person 0, 1=Person 1, 2=Person 2, 4=Person 4}",
            readAll(result.dataset()).toString());
      }
    }
  }

  @Test
  public void testWhenMatchedFailWithMatches() throws Exception {
    // Test fail when there are matched rows

    try (VectorSchemaRoot source = buildSource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        String originalDataset = readAll(dataset).toString();

        Assertions.assertThrows(
            Exception.class,
            () ->
                dataset.mergeInsert(
                    new MergeInsertParams(Collections.singletonList("id")).withMatchedFail(),
                    sourceStream));

        // Verify dataset remains unchanged
        Assertions.assertEquals(
            originalDataset,
            readAll(dataset).toString(),
            "Dataset should remain unchanged after failed mergeInsert");
      }
    }
  }

  @Test
  public void testWhenMatchedFailWithoutMatches() throws Exception {
    // Test success when there are no matched rows

    try (VectorSchemaRoot root = VectorSchemaRoot.create(testDataset.getSchema(), allocator)) {
      root.allocateNew();

      IntVector idVector = (IntVector) root.getVector("id");
      VarCharVector nameVector = (VarCharVector) root.getVector("name");

      List<Integer> sourceIds = Arrays.asList(100, 101, 102);
      for (int i = 0; i < sourceIds.size(); i++) {
        idVector.setSafe(i, sourceIds.get(i));
        String name = "New Data " + sourceIds.get(i);
        nameVector.setSafe(i, name.getBytes(StandardCharsets.UTF_8));
      }

      root.setRowCount(sourceIds.size());

      try (ArrowArrayStream sourceStream = convertToStream(root, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id")).withMatchedFail(),
                sourceStream);

        // Verify new data is inserted
        Map<Integer, String> resultMap = readAll(result.dataset());
        for (int id : sourceIds) {
          Assertions.assertTrue(resultMap.containsKey(id));
          Assertions.assertEquals("New Data " + id, resultMap.get(id));
        }
      }
    }
  }

  @Test
  public void testWhenMatchedDelete() throws Exception {
    // Test delete matched target rows if expression is true

    try (VectorSchemaRoot source = buildSource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedDelete()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing),
                sourceStream);

        Assertions.assertEquals("{3=Person 3, 4=Person 4}", readAll(result.dataset()).toString());
      }
    }
  }

  @Test
  public void testWhenMatchedDeleteIf() throws Exception {
    try (VectorSchemaRoot source = buildSource(testDataset.getSchema(), allocator);
        ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
      MergeInsertResult result =
          dataset.mergeInsert(
              new MergeInsertParams(Collections.singletonList("id"))
                  .withMatchedDeleteIf("source.name = 'Source 1'")
                  .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing),
              sourceStream);

      Assertions.assertEquals(1, result.stats().numDeletedRows());
      Assertions.assertEquals(
          "{0=Person 0, 2=Person 2, 3=Person 3, 4=Person 4}", readAll(result.dataset()).toString());
    }
  }

  @Test
  public void testUnconditionalMatchedDeleteReplacesCondition() throws Exception {
    try (VectorSchemaRoot source = buildSource(testDataset.getSchema(), allocator);
        ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
      MergeInsertResult result =
          dataset.mergeInsert(
              new MergeInsertParams(Collections.singletonList("id"))
                  .withMatchedDeleteIf("source.name = 'Source 1'")
                  .withMatchedDelete()
                  .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing),
              sourceStream);

      Assertions.assertEquals(3, result.stats().numDeletedRows());
      Assertions.assertEquals("{3=Person 3, 4=Person 4}", readAll(result.dataset()).toString());
    }
  }

  @Test
  public void testUncommittedMergeInsertPublishesOnCommit() throws Exception {
    String path = dataset.uri();
    long originalVersion = dataset.version();
    try (VectorSchemaRoot source = buildSource(testDataset.getSchema(), allocator);
        ArrowArrayStream stream = convertToStream(source, allocator);
        UncommittedMergeInsertResult result =
            dataset.mergeInsertUncommitted(new MergeInsertParams(List.of("id")), stream);
        Dataset beforeCommit = Dataset.open(path, allocator)) {
      Assertions.assertSame(dataset, result.getDataset());
      Assertions.assertEquals(originalVersion, result.getTransaction().readVersion());
      Assertions.assertEquals(3, result.getStats().numInsertedRows());
      Assertions.assertEquals(0, result.getStats().numUpdatedRows());
      Assertions.assertEquals(0, result.getStats().numDeletedRows());
      Assertions.assertEquals(1, result.getStats().numAttempts());
      Assertions.assertTrue(result.getStats().bytesWritten() > 0);
      Assertions.assertTrue(result.getStats().numFilesWritten() > 0);
      Assertions.assertEquals(originalVersion, beforeCommit.version());
      Assertions.assertEquals(5, beforeCommit.countRows());

      try (Dataset committed = new CommitBuilder(result.dataset()).execute(result.transaction());
          Dataset reopened = Dataset.open(path, allocator)) {
        Assertions.assertEquals(originalVersion + 1, committed.version());
        Assertions.assertEquals(committed.version(), reopened.version());
        Assertions.assertEquals(8, reopened.countRows());
        Assertions.assertEquals(
            Map.of(
                0,
                "Person 0",
                1,
                "Person 1",
                2,
                "Person 2",
                3,
                "Person 3",
                4,
                "Person 4",
                7,
                "Source 7",
                8,
                "Source 8",
                9,
                "Source 9"),
            readAll(reopened));
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  public void testUncommittedMergeInsertSameFragmentConflicts(boolean commitByUri)
      throws Exception {
    String path = tempDir.resolve("same-fragment").toString();
    MergeInsertParams params =
        new MergeInsertParams(List.of("id"))
            .withMatchedUpdateAll()
            .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing)
            .withWriteMode(MergeInsertParams.MergeWriteMode.RewriteRows);
    try (Dataset target = writePreparedMergeTarget(path, testDataset.getSchema());
        UncommittedMergeInsertResult first = prepareMerge(target, params, 0, "First");
        UncommittedMergeInsertResult disjoint = prepareMerge(target, params, 1, "Disjoint");
        UncommittedMergeInsertResult overlapping = prepareMerge(target, params, 1, "Overlapping")) {
      List<Fragment> fragments = target.getFragments();
      Assertions.assertEquals(2, fragments.size());
      FragmentMetadata originalFragment = fragments.get(0).metadata();
      Long metadataSize = originalFragment.getFiles().get(0).getFileMetadataSizeBytes();
      Assertions.assertNotNull(metadataSize);
      Assertions.assertEquals(1, first.stats().numUpdatedRows());
      Assertions.assertEquals(1, disjoint.stats().numUpdatedRows());
      Assertions.assertEquals(1, overlapping.stats().numUpdatedRows());
      Assertions.assertEquals(target.version(), disjoint.transaction().readVersion());
      CommitBuilder builder =
          commitByUri ? new CommitBuilder(path, allocator) : new CommitBuilder(target);
      try (Dataset committedFirst = builder.execute(first);
          Dataset committedDisjoint = builder.execute(disjoint.transaction())) {
        Assertions.assertEquals(committedFirst.version() + 1, committedDisjoint.version());
        RuntimeException conflict =
            Assertions.assertThrows(
                RuntimeException.class, () -> builder.execute(overlapping).close());
        Assertions.assertTrue(
            conflict.getMessage().contains("both modified rows at addresses"),
            conflict.getMessage());

        try (Dataset reopened = Dataset.open(path, allocator)) {
          Assertions.assertEquals(committedDisjoint.version(), reopened.version());
          Assertions.assertEquals(
              metadataSize,
              reopened
                  .getFragment(originalFragment.getId())
                  .metadata()
                  .getFiles()
                  .get(0)
                  .getFileMetadataSizeBytes());
          Assertions.assertEquals(5, reopened.countRows());
          Assertions.assertEquals(
              Map.of(0, "First", 1, "Disjoint", 2, "Person 2", 3, "Person 3", 4, "Person 4"),
              readAll(reopened));
        }
      }
    }
  }

  @Test
  public void testUncommittedMergeInsertMatchedDelete() throws Exception {
    String path = dataset.uri();
    long originalVersion = dataset.version();
    Schema keys = new Schema(List.of(dataset.getSchema().findField("id")));
    MergeInsertParams params =
        new MergeInsertParams(List.of("id"))
            .withMatchedDelete()
            .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing);
    try (VectorSchemaRoot source = VectorSchemaRoot.create(keys, allocator)) {
      source.allocateNew();
      IntVector ids = (IntVector) source.getVector("id");
      ids.setSafe(0, 2);
      ids.setSafe(1, 7);
      source.setRowCount(2);
      try (ArrowArrayStream stream = convertToStream(source, allocator);
          UncommittedMergeInsertResult result = dataset.mergeInsertUncommitted(params, stream)) {
        Assertions.assertEquals(1, result.stats().numDeletedRows());
        Assertions.assertEquals(originalVersion, dataset.latestVersion());
        try (Dataset committed = dataset.commitTransaction(result.transaction());
            Dataset reopened = Dataset.open(path, allocator)) {
          Assertions.assertEquals(originalVersion + 1, committed.version());
          Assertions.assertEquals(committed.version(), reopened.version());
          Assertions.assertEquals(
              Map.of(0, "Person 0", 1, "Person 1", 3, "Person 3", 4, "Person 4"),
              readAll(reopened));
        }
      }
    }
  }

  @Test
  public void testUncommittedMergeInsertPrimaryKeyConflict() throws Exception {
    String path = tempDir.resolve("primary-key-conflict").toString();
    MergeInsertParams params = new MergeInsertParams(List.of("id")).withMatchedUpdateAll();
    try (Dataset target = writePreparedMergeTarget(path, primaryKeySchema());
        UncommittedMergeInsertResult first = prepareMerge(target, params, 100, "First insert");
        UncommittedMergeInsertResult second = prepareMerge(target, params, 100, "Second insert");
        Dataset committed = target.commitTransaction(first.transaction())) {
      Update update = Assertions.assertInstanceOf(Update.class, second.transaction().operation());
      Assertions.assertTrue(update.getInsertedRowsFilter().isPresent());
      RuntimeException conflict =
          Assertions.assertThrows(
              RuntimeException.class,
              () -> new CommitBuilder(committed).execute(second.transaction()).close());
      Assertions.assertTrue(
          conflict.getMessage().contains("Retryable commit conflict"), conflict.getMessage());
      try (Dataset reopened = Dataset.open(path, allocator)) {
        Assertions.assertEquals(committed.version(), reopened.version());
        Assertions.assertEquals(1, reopened.countRows("id = 100"));
        Assertions.assertEquals("First insert", readAll(reopened).get(100));
      }
    }
  }

  @Test
  public void testUncommittedMergeInsertPreservesMemWalCompaction() throws Exception {
    String path = tempDir.resolve("memwal-compaction").toString();
    String shardId = UUID.randomUUID().toString();
    try (Dataset target = writePreparedMergeTarget(path, primaryKeySchema())) {
      target.initializeMemWal(new InitializeMemWalParams().withUnsharded());
      String dirId = target.memWalIndexDetails().orElseThrow().dirId();
      MergeInsertParams params =
          new MergeInsertParams(List.of("id"))
              .withMatchedUpdateAll()
              .markSstablesAsCompacted(dirId, List.of(new CompactedSsTable(shardId, 7)));
      try (UncommittedMergeInsertResult result = prepareMerge(target, params, 100, "Compacted");
          Dataset committed = new CommitBuilder(target).execute(result);
          Dataset reopened = Dataset.open(path, allocator);
          Transaction persisted = reopened.readTransaction().orElseThrow()) {
        Assertions.assertEquals(committed.version(), reopened.version());
        Assertions.assertEquals("Compacted", readAll(reopened).get(100));
        Update update = Assertions.assertInstanceOf(Update.class, persisted.operation());
        Assertions.assertTrue(update.getInsertedRowsFilter().isPresent());
        Assertions.assertEquals(Optional.of(dirId), update.getMemWalDirId());
        Assertions.assertEquals(1, update.getCompactedSstables().size());
        CompactedSsTable compacted = update.getCompactedSstables().get(0);
        Assertions.assertEquals(shardId, compacted.getShardId());
        Assertions.assertEquals(7, compacted.getGeneration());
      }
    }
  }

  @ParameterizedTest
  @CsvSource({"false,false", "false,true", "true,false", "true,true"})
  public void testUncommittedMergeInsertAllocatorLifetime(
      boolean callerOwnsAllocator, boolean useCommitBuilder) throws Exception {
    String path = dataset.uri();
    MergeInsertParams params =
        new MergeInsertParams(List.of("id"))
            .withMatchedUpdateAll()
            .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing);
    try (Dataset source = callerOwnsAllocator ? Dataset.open(path, allocator) : Dataset.open(path);
        UncommittedMergeInsertResult result = prepareMerge(source, params, 0, "Updated");
        Dataset committed =
            useCommitBuilder
                ? new CommitBuilder(source).execute(result.transaction())
                : source.commitTransaction(result)) {
      BufferAllocator committedAllocator = committed.allocator();
      source.close();
      Assertions.assertEquals("Updated", readAll(committed).get(0));
      committed.close();
      if (callerOwnsAllocator) {
        Assertions.assertSame(allocator, committedAllocator);
        allocator.assertOpen();
      } else {
        Assertions.assertThrows(IllegalStateException.class, committedAllocator::assertOpen);
      }
    }
  }

  private Dataset writePreparedMergeTarget(String path, Schema schema) throws Exception {
    try (VectorSchemaRoot root =
            buildSourceFrom(
                schema,
                allocator,
                List.of(0, 1, 2, 3, 4),
                List.of("Person 0", "Person 1", "Person 2", "Person 3", "Person 4"));
        ArrowArrayStream stream = convertToStream(root, allocator)) {
      return Dataset.write().allocator(allocator).stream(stream)
          .uri(path)
          .maxRowsPerFile(3)
          .execute();
    }
  }

  private Schema primaryKeySchema() {
    return new Schema(
        List.of(
            new Field(
                "id",
                new FieldType(
                    false,
                    new ArrowType.Int(32, true),
                    null,
                    Map.of("lance-schema:unenforced-primary-key", "true")),
                null),
            testDataset.getSchema().findField("name")));
  }

  private UncommittedMergeInsertResult prepareMerge(
      Dataset target, MergeInsertParams params, int id, String name) throws Exception {
    try (VectorSchemaRoot source =
            buildSourceFrom(target.getSchema(), allocator, List.of(id), List.of(name));
        ArrowArrayStream stream = convertToStream(source, allocator)) {
      return target.mergeInsertUncommitted(params, stream);
    }
  }

  private VectorSchemaRoot buildSource(Schema schema, RootAllocator allocator) {
    List<Integer> sourceIds = Arrays.asList(0, 1, 2, 7, 8, 9);

    VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
    root.allocateNew();

    IntVector idVector = (IntVector) root.getVector("id");
    VarCharVector nameVector = (VarCharVector) root.getVector("name");

    for (int i = 0; i < sourceIds.size(); i++) {
      idVector.setSafe(i, sourceIds.get(i));
      String name = "Source " + sourceIds.get(i);
      nameVector.setSafe(i, name.getBytes(StandardCharsets.UTF_8));
    }

    root.setRowCount(sourceIds.size());

    return root;
  }

  /**
   * Build a source whose join key {@code id=0} appears twice ("First 0", then "Second 0"), so the
   * source-dedupe behavior is exercised. Remaining ids (3, 4) are unique matches.
   */
  private VectorSchemaRoot buildDuplicateKeySource(Schema schema, RootAllocator allocator) {
    List<Integer> sourceIds = Arrays.asList(0, 0, 3, 4);
    List<String> sourceNames = Arrays.asList("First 0", "Second 0", "Source 3", "Source 4");

    VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
    root.allocateNew();

    IntVector idVector = (IntVector) root.getVector("id");
    VarCharVector nameVector = (VarCharVector) root.getVector("name");

    for (int i = 0; i < sourceIds.size(); i++) {
      idVector.setSafe(i, sourceIds.get(i));
      nameVector.setSafe(i, sourceNames.get(i).getBytes(StandardCharsets.UTF_8));
    }

    root.setRowCount(sourceIds.size());

    return root;
  }

  /**
   * Build a key-only source (only the join key column) whose key {@code id=0} appears twice. A pure
   * delete over such a source routes through the delete-only plan, exercising source dedupe there.
   */
  private VectorSchemaRoot buildDuplicateKeyOnlySource(Schema schema, RootAllocator allocator) {
    Field idField = schema.findField("id");
    Schema keyOnlySchema = new Schema(Collections.singletonList(idField));

    List<Integer> sourceIds = Arrays.asList(0, 0);

    VectorSchemaRoot root = VectorSchemaRoot.create(keyOnlySchema, allocator);
    root.allocateNew();

    IntVector idVector = (IntVector) root.getVector("id");
    for (int i = 0; i < sourceIds.size(); i++) {
      idVector.setSafe(i, sourceIds.get(i));
    }

    root.setRowCount(sourceIds.size());

    return root;
  }

  /**
   * Build a full-schema source from parallel {@code (id, name)} lists. A {@code null} id is written
   * as a NULL join key, which merge insert never treats as a duplicate (SQL {@code NULL != NULL}).
   */
  private VectorSchemaRoot buildSourceFrom(
      Schema schema, RootAllocator allocator, List<Integer> ids, List<String> names) {
    VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
    root.allocateNew();

    IntVector idVector = (IntVector) root.getVector("id");
    VarCharVector nameVector = (VarCharVector) root.getVector("name");

    for (int i = 0; i < ids.size(); i++) {
      if (ids.get(i) == null) {
        idVector.setNull(i);
      } else {
        idVector.setSafe(i, ids.get(i));
      }
      nameVector.setSafe(i, names.get(i).getBytes(StandardCharsets.UTF_8));
    }

    root.setRowCount(ids.size());

    return root;
  }

  private ArrowArrayStream convertToStream(VectorSchemaRoot root, RootAllocator allocator)
      throws Exception {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
      writer.start();
      writer.writeBatch();
      writer.end();
    }

    ByteArrayInputStream in = new ByteArrayInputStream(out.toByteArray());
    ArrowStreamReader reader = new ArrowStreamReader(in, allocator);

    ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator);
    Data.exportArrayStream(allocator, reader, stream);

    return stream;
  }

  @Test
  public void testSourceDedupeFirstSeenKeepsFirst() throws Exception {
    // Source has two rows for id=0 ("First 0" then "Second 0"). FirstSeen keeps
    // the first encountered row and skips the duplicate.

    try (VectorSchemaRoot source = buildDuplicateKeySource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedUpdateAll()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.InsertAll)
                    .withSourceDedupeBehavior(MergeInsertParams.SourceDedupeBehavior.FirstSeen),
                sourceStream);

        Assertions.assertEquals(
            "{0=First 0, 1=Person 1, 2=Person 2, 3=Source 3, 4=Source 4}",
            readAll(result.dataset()).toString(),
            "FirstSeen should keep the first duplicate source row (id=0) and update unique matches");
      }
    }
  }

  @Test
  public void testSourceDedupeFailWithDuplicates() throws Exception {
    // Default behavior (Fail) must error when the source contains duplicate join keys.

    try (VectorSchemaRoot source = buildDuplicateKeySource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        String originalDataset = readAll(dataset).toString();

        Exception ex =
            Assertions.assertThrows(
                Exception.class,
                () ->
                    dataset.mergeInsert(
                        new MergeInsertParams(Collections.singletonList("id"))
                            .withMatchedUpdateAll()
                            .withNotMatched(MergeInsertParams.WhenNotMatched.InsertAll),
                        sourceStream));

        Assertions.assertNotNull(ex.getMessage(), "exception should carry a message");
        Assertions.assertTrue(
            ex.getMessage().contains("Ambiguous merge inserts are prohibited"),
            "Fail should report the ambiguous-merge cause, got: " + ex.getMessage());

        Assertions.assertEquals(
            originalDataset,
            readAll(dataset).toString(),
            "Dataset should remain unchanged after a failed mergeInsert");
      }
    }
  }

  @Test
  public void testSourceDedupeDeleteFullSchemaFirstSeen() throws Exception {
    // Full-schema delete: source id=0 is duplicated ("First 0", then "Second 0").
    // FirstSeen deletes the matched target row once and skips the duplicate; ids
    // 3 and 4 are unique matches that are also deleted.

    try (VectorSchemaRoot source = buildDuplicateKeySource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedDelete()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.InsertAll)
                    .withSourceDedupeBehavior(MergeInsertParams.SourceDedupeBehavior.FirstSeen),
                sourceStream);

        Assertions.assertEquals(
            "{1=Person 1, 2=Person 2}",
            readAll(result.dataset()).toString(),
            "FirstSeen should delete each matched target row once, skipping the duplicate id=0");
      }
    }
  }

  @Test
  public void testSourceDedupeDeleteFullSchemaFailWithDuplicates() throws Exception {
    // Full-schema delete with Fail must reject the ambiguous duplicate source key
    // and leave the target unchanged.

    try (VectorSchemaRoot source = buildDuplicateKeySource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        String originalDataset = readAll(dataset).toString();

        Exception ex =
            Assertions.assertThrows(
                Exception.class,
                () ->
                    dataset.mergeInsert(
                        new MergeInsertParams(Collections.singletonList("id"))
                            .withMatchedDelete()
                            .withNotMatched(MergeInsertParams.WhenNotMatched.InsertAll)
                            .withSourceDedupeBehavior(MergeInsertParams.SourceDedupeBehavior.Fail),
                        sourceStream));

        Assertions.assertNotNull(ex.getMessage(), "exception should carry a message");
        Assertions.assertTrue(
            ex.getMessage().contains("Ambiguous merge inserts are prohibited"),
            "Fail should report the ambiguous-merge cause, got: " + ex.getMessage());

        Assertions.assertEquals(
            originalDataset,
            readAll(dataset).toString(),
            "Dataset should remain unchanged after a failed delete mergeInsert");
      }
    }
  }

  @Test
  public void testSourceDedupeDeleteOnlyKeyOnlyFirstSeen() throws Exception {
    // Key-only delete-only plan: the source carries just the join key and id=0 is
    // duplicated. FirstSeen deletes the matched target row once and skips the
    // duplicate; no other rows are touched.

    try (VectorSchemaRoot source =
        buildDuplicateKeyOnlySource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedDelete()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing)
                    .withSourceDedupeBehavior(MergeInsertParams.SourceDedupeBehavior.FirstSeen),
                sourceStream);

        Assertions.assertEquals(
            "{1=Person 1, 2=Person 2, 3=Person 3, 4=Person 4}",
            readAll(result.dataset()).toString(),
            "FirstSeen should delete the matched id=0 once and skip the duplicate");
      }
    }
  }

  @Test
  public void testSourceDedupeDeleteOnlyKeyOnlyFailWithDuplicates() throws Exception {
    // Key-only delete-only plan with Fail must reject the ambiguous duplicate
    // source key and leave the target unchanged.

    try (VectorSchemaRoot source =
        buildDuplicateKeyOnlySource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        String originalDataset = readAll(dataset).toString();

        Exception ex =
            Assertions.assertThrows(
                Exception.class,
                () ->
                    dataset.mergeInsert(
                        new MergeInsertParams(Collections.singletonList("id"))
                            .withMatchedDelete()
                            .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing)
                            .withSourceDedupeBehavior(MergeInsertParams.SourceDedupeBehavior.Fail),
                        sourceStream));

        Assertions.assertNotNull(ex.getMessage(), "exception should carry a message");
        Assertions.assertTrue(
            ex.getMessage().contains("Ambiguous merge inserts are prohibited"),
            "Fail should report the ambiguous-merge cause, got: " + ex.getMessage());

        Assertions.assertEquals(
            originalDataset,
            readAll(dataset).toString(),
            "Dataset should remain unchanged after a failed delete-only mergeInsert");
      }
    }
  }

  @Test
  public void testSourceDedupeFailAllowsUnmatchedDuplicateKeys() throws Exception {
    // Boundary: Fail only rejects multiple source rows matching the SAME target row.
    // Two unmatched source rows share id=10 (no target match), so Fail must NOT error
    // and both rows are inserted.

    try (VectorSchemaRoot source =
        buildSourceFrom(
            testDataset.getSchema(),
            allocator,
            Arrays.asList(10, 10),
            Arrays.asList("First 10", "Second 10"))) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedUpdateAll()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.InsertAll)
                    .withSourceDedupeBehavior(MergeInsertParams.SourceDedupeBehavior.Fail),
                sourceStream);

        Assertions.assertEquals(
            2,
            result.stats().numInsertedRows(),
            "Fail should insert both unmatched duplicate-key rows, not reject them");
        Assertions.assertEquals(
            7, result.dataset().countRows(), "Base 5 rows plus 2 unmatched inserts for id=10");
      }
    }
  }

  @Test
  public void testSourceDedupeFirstSeenDedupesUnmatchedKeys() throws Exception {
    // Boundary: FirstSeen deduplicates unmatched rows that would otherwise insert the
    // same non-null join key more than once. Two unmatched id=10 rows collapse to one.

    try (VectorSchemaRoot source =
        buildSourceFrom(
            testDataset.getSchema(),
            allocator,
            Arrays.asList(10, 10),
            Arrays.asList("First 10", "Second 10"))) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedUpdateAll()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.InsertAll)
                    .withSourceDedupeBehavior(MergeInsertParams.SourceDedupeBehavior.FirstSeen),
                sourceStream);

        Assertions.assertEquals(
            1,
            result.stats().numInsertedRows(),
            "FirstSeen should insert only the first row for the duplicate key id=10");
        TreeMap<Integer, String> rows = readAll(result.dataset());
        Assertions.assertEquals(6, rows.size(), "Base 5 rows plus 1 deduplicated insert for id=10");
        Assertions.assertEquals(
            "First 10",
            rows.get(10),
            "FirstSeen should keep the first unmatched row for the duplicate key id=10");
      }
    }
  }

  @Test
  public void testSourceDedupeNullKeysNeverDuplicate() throws Exception {
    // Boundary: rows whose join key is NULL are never duplicates, because merge insert
    // uses SQL equality where NULL does not equal NULL. Even under FirstSeen, two NULL-key
    // rows are both inserted.

    try (VectorSchemaRoot source =
        buildSourceFrom(
            testDataset.getSchema(),
            allocator,
            Arrays.asList((Integer) null, (Integer) null),
            Arrays.asList("Null A", "Null B"))) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedUpdateAll()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.InsertAll)
                    .withSourceDedupeBehavior(MergeInsertParams.SourceDedupeBehavior.FirstSeen),
                sourceStream);

        Assertions.assertEquals(
            2,
            result.stats().numInsertedRows(),
            "NULL join keys are never duplicates, so both rows insert even under FirstSeen");
        Assertions.assertEquals(
            7, result.dataset().countRows(), "Base 5 rows plus 2 NULL-key inserts");
      }
    }
  }

  @Test
  public void testMergeInsertWithoutIndex() throws Exception {
    // Verify that merge insert with useIndex=false still completes and
    // produces results consistent with the default (useIndex=true).

    try (VectorSchemaRoot source = buildSource(testDataset.getSchema(), allocator)) {
      try (ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            dataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedUpdateAll()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.InsertAll)
                    .withUseIndex(false),
                sourceStream);

        Assertions.assertEquals(
            "{0=Source 0, 1=Source 1, 2=Source 2, 3=Person 3, 4=Person 4, 7=Source 7, 8=Source 8, 9=Source 9}",
            readAll(result.dataset()).toString(),
            "merge insert with useIndex=false should produce correct upsert results");
      }
    }
  }

  // One of three rows in each fragment matches, so Auto moves whole rows on the
  // indexed partial-schema path, just as RewriteRows does.
  @ParameterizedTest
  @CsvSource({"Auto, 3", "RewriteRows, 3"})
  public void testWriteModeOnIndexedPartialUpdate(
      MergeInsertParams.MergeWriteMode writeMode, int expectedFragments) throws Exception {
    try (Dataset wideDataset = createWideDataset()) {
      createIdIndex(wideDataset);

      try (VectorSchemaRoot source = buildPartialSource(1, 4);
          ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            wideDataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedUpdateAll()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing)
                    .withWriteMode(writeMode),
                sourceStream);

        Assertions.assertEquals(2, result.stats().numUpdatedRows());
        try (Dataset merged = result.dataset()) {
          Assertions.assertEquals(expectedFragments, merged.getFragments().size());
          Assertions.assertEquals(WIDE_AFTER_UPDATE, readWide(merged).toString());
        }
      }
    }
  }

  @Test
  public void testWriteModeRewriteColumns() throws Exception {
    try (Dataset wideDataset = createWideDataset()) {
      try (VectorSchemaRoot source = buildPartialSource(1, 4);
          ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        MergeInsertResult result =
            wideDataset.mergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedUpdateAll()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing)
                    .withWriteMode(MergeInsertParams.MergeWriteMode.RewriteColumns),
                sourceStream);

        Assertions.assertEquals(2, result.stats().numUpdatedRows());
        try (Dataset merged = result.dataset()) {
          Assertions.assertEquals(2, merged.getFragments().size());
          // "score", which the source omits, is carried through untouched.
          Assertions.assertEquals(WIDE_AFTER_UPDATE, readWide(merged).toString());
        }
      }
    }
  }

  @Test
  public void testWriteModeRewriteColumnsRejectsInserts() throws Exception {

    try (Dataset wideDataset = createWideDataset()) {
      try (VectorSchemaRoot source = buildPartialSource(100);
          ArrowArrayStream sourceStream = convertToStream(source, allocator)) {
        Exception e =
            Assertions.assertThrows(
                Exception.class,
                () ->
                    wideDataset.mergeInsert(
                        // WhenNotMatched defaults to InsertAll.
                        new MergeInsertParams(Collections.singletonList("id"))
                            .withMatchedUpdateAll()
                            .withWriteMode(MergeInsertParams.MergeWriteMode.RewriteColumns)
                            .withConflictRetries(0),
                        sourceStream));
        Assertions.assertTrue(
            e.getMessage().contains("RewriteColumns cannot express"),
            "expected the RewriteColumns rejection, got: " + e.getMessage());
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  public void testAnalyzeMergeInsert(boolean indexed) throws Exception {
    try (Dataset wide = createWideDataset()) {
      if (indexed) {
        createIdIndex(wide);
      }
      long version = wide.version();
      String before = readWide(wide).toString();
      try (VectorSchemaRoot source = buildPartialSource(1, 4);
          ArrowArrayStream stream = convertToStream(source, allocator)) {
        MergeInsertAnalysis report =
            wide.analyzeMergeInsert(
                new MergeInsertParams(Collections.singletonList("id"))
                    .withMatchedUpdateAll()
                    .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing)
                    .withWriteMode(MergeInsertParams.MergeWriteMode.RewriteColumns),
                stream);
        Assertions.assertEquals(
            MergeInsertAnalysis.Outcome.COMPLETE, report.getExecution().getOutcome());
        Assertions.assertEquals(Optional.of(indexed), report.getIndexUsed());
        Assertions.assertEquals(indexed ? 1 : 0, report.getJoinIndexSegments().getAsLong());
        Assertions.assertEquals(
            MergeInsertAnalysis.WriteMode.REWRITE_COLUMNS, report.getWriteMode());
        Assertions.assertEquals(2, report.getStats().get().getNumUpdatedRows());
        Assertions.assertEquals(2, report.getFragmentsTouched().getAsLong());
        Assertions.assertTrue(report.getReplaySpills().getBytesWritten().getAsLong() > 0);
        Assertions.assertTrue(report.getReplaySpills().getBytesRead().getAsLong() > 0);
        Assertions.assertFalse(report.getScratchSpills().isPresent());
        Assertions.assertTrue(
            report.getSubplans().stream()
                .anyMatch(plan -> plan.getPurpose().equals("fragment_update_sort")));
        Assertions.assertTrue(report.getJoinDurationNs().isPresent());
        MergeInsertAnalysis decoded = new MergeInsertAnalysis(report.toBytes());
        Assertions.assertEquals(report.getOperationId(), decoded.getOperationId());
        Assertions.assertEquals(
            report.getReplaySpills().getBytesWritten(),
            decoded.getReplaySpills().getBytesWritten());
      }
      try (VectorSchemaRoot source = buildPartialSource(100);
          ArrowArrayStream stream = convertToStream(source, allocator)) {
        MergeInsertAnalysis insertReport =
            wide.analyzeMergeInsert(
                new MergeInsertParams(Collections.singletonList("id")).withMatchedDoNothing(),
                stream);
        Assertions.assertEquals(
            MergeInsertAnalysis.Outcome.COMPLETE, insertReport.getExecution().getOutcome());
        Assertions.assertEquals(Optional.of(indexed), insertReport.getIndexUsed());
        Assertions.assertEquals(indexed ? 1 : 0, insertReport.getJoinIndexSegments().getAsLong());
        Assertions.assertEquals(
            MergeInsertAnalysis.WriteMode.REWRITE_ROWS, insertReport.getWriteMode());
        Assertions.assertEquals(0, insertReport.getStats().get().getNumUpdatedRows());
        Assertions.assertEquals(1, insertReport.getStats().get().getNumInsertedRows());
        Assertions.assertEquals(0, insertReport.getFragmentsTouched().getAsLong());
      }
      Assertions.assertEquals(version, wide.version());
      Assertions.assertEquals(before, readWide(wide).toString());
    }
  }

  @Test
  public void testAnalyzeMergeInsertSourceFailure() throws Exception {
    try (Dataset wide = createWideDataset();
        ArrowReader reader =
            new ArrowReader(allocator) {
              @Override
              protected Schema readSchema() {
                return PARTIAL_SOURCE_SCHEMA;
              }

              @Override
              public boolean loadNextBatch() throws IOException {
                throw new IOException("analysis source failed");
              }

              @Override
              public long bytesRead() {
                return 0;
              }

              @Override
              protected void closeReadSource() {}
            };
        ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
      long version = wide.version();
      String before = readWide(wide).toString();
      Data.exportArrayStream(allocator, reader, stream);
      MergeInsertAnalysis report =
          wide.analyzeMergeInsert(
              new MergeInsertParams(Collections.singletonList("id"))
                  .withMatchedUpdateAll()
                  .withNotMatched(MergeInsertParams.WhenNotMatched.DoNothing),
              stream);
      Assertions.assertEquals(
          MergeInsertAnalysis.Outcome.FAILED, report.getExecution().getOutcome());
      Assertions.assertTrue(
          report.getExecution().getError().get().contains("analysis source failed"));
      Assertions.assertFalse(report.getStats().isPresent());
      Assertions.assertFalse(report.getFragmentsTouched().isPresent());
      Assertions.assertEquals(version, wide.version());
      Assertions.assertEquals(before, readWide(wide).toString());
    }
  }

  /** A dataset of 6 rows over 2 fragments, whose "score" column no partial source carries. */
  private Dataset createWideDataset() {
    String path = tempDir.resolve(UUID.randomUUID().toString()).toString();
    Dataset.create(allocator, path, WIDE_SCHEMA, new WriteParams.Builder().build()).close();

    List<FragmentMetadata> fragments;
    try (VectorSchemaRoot root = VectorSchemaRoot.create(WIDE_SCHEMA, allocator)) {
      root.allocateNew();
      IntVector idVector = (IntVector) root.getVector("id");
      VarCharVector nameVector = (VarCharVector) root.getVector("name");
      IntVector scoreVector = (IntVector) root.getVector("score");
      for (int i = 0; i < 6; i++) {
        idVector.setSafe(i, i);
        nameVector.setSafe(i, ("Person " + i).getBytes(StandardCharsets.UTF_8));
        scoreVector.setSafe(i, i * 10);
      }
      root.setRowCount(6);
      fragments =
          Fragment.create(
              path, allocator, root, new WriteParams.Builder().withMaxRowsPerFile(3).build());
    }

    Dataset wideDataset =
        Dataset.commit(allocator, path, new FragmentOperation.Append(fragments), Optional.of(1L));
    Assertions.assertEquals(2, wideDataset.getFragments().size());
    return wideDataset;
  }

  private void createIdIndex(Dataset dataset) {
    IndexParams indexParams =
        IndexParams.builder().setScalarIndexParams(ScalarIndexParams.create("btree", "{}")).build();
    dataset.createIndex(
        IndexOptions.builder(Collections.singletonList("id"), IndexType.BTREE, indexParams)
            .withIndexName("id_btree")
            .replace(true)
            .build());
  }

  /** A source over {@link #WIDE_SCHEMA} minus "score", renaming the rows it names. */
  private VectorSchemaRoot buildPartialSource(int... ids) {
    VectorSchemaRoot source = VectorSchemaRoot.create(PARTIAL_SOURCE_SCHEMA, allocator);
    source.allocateNew();
    IntVector idVector = (IntVector) source.getVector("id");
    VarCharVector nameVector = (VarCharVector) source.getVector("name");
    for (int i = 0; i < ids.length; i++) {
      idVector.setSafe(i, ids[i]);
      nameVector.setSafe(i, ("Updated " + ids[i]).getBytes(StandardCharsets.UTF_8));
    }
    source.setRowCount(ids.length);
    return source;
  }

  /** Reads a {@link #WIDE_SCHEMA} dataset as id -&gt; "name/score". */
  private TreeMap<Integer, String> readWide(Dataset dataset) throws Exception {
    TreeMap<Integer, String> rows = new TreeMap<>();
    try (ArrowReader reader = dataset.newScan().scanBatches()) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot batch = reader.getVectorSchemaRoot();
        IntVector ids = (IntVector) batch.getVector("id");
        VarCharVector names = (VarCharVector) batch.getVector("name");
        IntVector scores = (IntVector) batch.getVector("score");
        for (int i = 0; i < batch.getRowCount(); i++) {
          rows.put(ids.get(i), new String(names.get(i)) + "/" + scores.get(i));
        }
      }
    }
    return rows;
  }

  private TreeMap<Integer, String> readAll(Dataset dataset) throws Exception {
    try (ArrowReader reader = dataset.newScan().scanBatches()) {
      TreeMap<Integer, String> map = new TreeMap<>();

      while (reader.loadNextBatch()) {
        VectorSchemaRoot batch = reader.getVectorSchemaRoot();
        for (int i = 0; i < batch.getRowCount(); i++) {
          IntVector idVector = (IntVector) batch.getVector("id");
          VarCharVector nameVector = (VarCharVector) batch.getVector("name");
          map.put(idVector.get(i), new String(nameVector.get(i)));
        }
      }

      return map;
    }
  }
}
