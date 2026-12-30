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

import org.lance.operation.Append;
import org.lance.operation.Delete;
import org.lance.operation.Operation;
import org.lance.operation.Overwrite;

import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.Comparator;
import java.util.Optional;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class ReadSnapshotTest {
  @TempDir Path tempDir;
  private BufferAllocator allocator;
  private String uri;

  @BeforeEach
  void setup() {
    allocator = new RootAllocator(Long.MAX_VALUE);
    uri = tempDir.resolve("data.lance").toString();
  }

  @AfterEach
  void tearDown() {
    allocator.close();
  }

  @Test
  void deleteOnlyInspectedBranchGeneration() {
    try (Dataset main = createTable(false)) {
      Branch before;
      try (Dataset old = createBranchWithRows(main, 2)) {
        before = main.branches().list().get(0);
        main.branches().deleteIfMatches(before);
      }
      try (Dataset replacement = createBranchWithRows(main, 3)) {
        RuntimeException error =
            assertThrows(RuntimeException.class, () -> main.branches().deleteIfMatches(before));
        assertMessageContains(error, "branch x no longer matches");
        try (Dataset fresh = main.checkout(Ref.ofBranch("x"))) {
          assertEquals(replacement.countRows(), fresh.countRows());
        }
      }
      main.branches().deleteIfMatches(main.branches().list().get(0));
      assertTrue(main.branches().list().isEmpty());
    }
  }

  // https://github.com/lance-format/lance/issues/12957
  @ParameterizedTest
  @CsvSource({"false, false", "true, false", "false, true", "true, true"})
  void testRejectsRecreatedBranch(boolean commitToUri, boolean extraVersion) {
    ReadSnapshot snapshot;
    Delete delete;
    String branchUri;
    try (Dataset main = createTable(false);
        Dataset oldBranch = createBranchWithRows(main, 2)) {
      snapshot = oldBranch.readSnapshot();
      delete = deleteLastFragment(oldBranch);
      branchUri = oldBranch.uri();
      main.branches().delete("x");
    }

    long latestVersion = snapshot.getVersion();
    try (Dataset main = open();
        Dataset newBranch = createBranchWithRows(main, 3)) {
      assertEquals(snapshot.getVersion(), newBranch.version());
      if (extraVersion) {
        appendRows(newBranch, 4).close();
        latestVersion++;
      }
    }

    try (Dataset main = open();
        Dataset fresh = main.checkout(Ref.ofBranch("x"))) {
      CommitBuilder builder =
          commitToUri ? new CommitBuilder(branchUri, allocator) : new CommitBuilder(fresh);
      RuntimeException error =
          assertThrows(
              RuntimeException.class,
              () -> commit(builder.readSnapshot(snapshot), snapshot.getVersion(), delete));
      assertMessageContains(error, "branch x was deleted and recreated");
    }
    try (Dataset main = open();
        Dataset latest = main.checkout(Ref.ofBranch("x"))) {
      assertEquals(latestVersion, latest.version());
      assertEquals(extraVersion ? 7 : 3, latest.countRows());
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testRejectsRecreatedMain(boolean enableTableUUID) throws Exception {
    ReadSnapshot snapshot;
    try (Dataset old = createTable(enableTableUUID)) {
      snapshot = old.readSnapshot();
    }
    try (Stream<Path> paths = Files.walk(tempDir.resolve("data.lance"))) {
      for (Path path : (Iterable<Path>) paths.sorted(Comparator.reverseOrder())::iterator) {
        Files.delete(path);
      }
    }

    try (Dataset recreated = createTable(enableTableUUID)) {
      assertEquals(snapshot.getVersion(), recreated.version());
      Append append = append(1);
      assertThrows(
          DatasetNotFoundException.class,
          () ->
              commit(
                  new CommitBuilder(recreated).readSnapshot(snapshot),
                  snapshot.getVersion(),
                  append));
    }
    try (Dataset latest = open()) {
      assertEquals(1, latest.version());
    }
  }

  @Test
  void testReportsRecreatedBranchWhenReadVersionIsGone() {
    // An Arrow schema is resolved against the read version before the commit.
    try (Dataset main = createTable(false);
        Dataset oldBranch = createBranchWithRows(main, 2)) {
      ReadSnapshot snapshot = oldBranch.readSnapshot();
      main.branches().delete("x");
      try (Dataset newBranch = main.createBranch("x", Ref.ofMain())) {
        assertTrue(newBranch.version() < snapshot.getVersion());
        Overwrite overwrite =
            Overwrite.builder().fragments(Collections.emptyList()).schema(main.getSchema()).build();
        RuntimeException error =
            assertThrows(
                RuntimeException.class,
                () ->
                    commit(
                        new CommitBuilder(newBranch).readSnapshot(snapshot),
                        snapshot.getVersion(),
                        overwrite));
        assertMessageContains(error, "branch x was deleted and recreated");
      }
    }
  }

  @ParameterizedTest
  @ValueSource(booleans = {false, true})
  void testCommitsWithSerializedSnapshot(boolean enableTableUUID) throws Exception {
    try (Dataset main = createTable(enableTableUUID);
        Dataset branch = createBranchWithRows(main, 2)) {
      ReadSnapshot snapshot = branch.readSnapshot();
      ReadSnapshot mainSnapshot = main.readSnapshot();
      assertEquals(2, snapshot.getVersion());
      assertEquals(Optional.of("x"), snapshot.getBranch());
      assertEquals(Optional.empty(), mainSnapshot.getBranch());
      assertEquals(snapshot, branch.readSnapshot());
      assertNotEquals(snapshot, mainSnapshot);

      ReadSnapshot received = roundTrip(snapshot);
      assertEquals(snapshot, received);
      assertEquals(snapshot.hashCode(), received.hashCode());
      assertEquals(snapshot.getVersion(), received.getVersion());
      assertEquals(snapshot.getBranch(), received.getBranch());

      // Versions committed since the snapshot are handled as in any other commit.
      appendRows(branch, 5).close();
      try (Dataset fresh = main.checkout(Ref.ofBranch("x"));
          Dataset committed =
              commit(
                  new CommitBuilder(fresh).readSnapshot(received),
                  received.getVersion(),
                  deleteLastFragment(branch))) {
        assertEquals(4, committed.version());
        assertEquals(5, committed.countRows());
      }

      try (Dataset committed =
          commit(
              new CommitBuilder(uri, allocator).readSnapshot(roundTrip(mainSnapshot)),
              mainSnapshot.getVersion(),
              append(1))) {
        assertEquals(2, committed.version());
      }
    }
  }

  @Test
  void testRejectsIncompatibleSnapshot() {
    try (Dataset main = createTable(false);
        Dataset branch = createBranchWithRows(main, 2)) {
      ReadSnapshot snapshot = branch.readSnapshot();
      Append append = append(1);
      assertThrows(
          IllegalArgumentException.class,
          () -> commit(new CommitBuilder(branch).readSnapshot(snapshot), 1, append));
      assertThrows(
          IllegalArgumentException.class,
          () -> commit(new CommitBuilder(main).readSnapshot(snapshot), 2, append));
      assertThrows(
          UnsupportedOperationException.class,
          () -> commit(new CommitBuilder(branch).detached(true).readSnapshot(snapshot), 2, append));
      assertThrows(NullPointerException.class, () -> new CommitBuilder(branch).readSnapshot(null));
    }
  }

  private Dataset createTable(boolean enableTableUUID) {
    WriteParams params = new WriteParams.Builder().withEnableTableUUID(enableTableUUID).build();
    return Dataset.create(
        allocator, uri, new TestUtils.SimpleTestDataset(allocator, uri).getSchema(), params);
  }

  private Dataset open() {
    return Dataset.open(uri, allocator);
  }

  private Dataset createBranchWithRows(Dataset main, int rowCount) {
    try (Dataset branch = main.createBranch("x", Ref.ofMain())) {
      return appendRows(branch, rowCount);
    }
  }

  private Dataset appendRows(Dataset target, int rowCount) {
    FragmentMetadata fragment =
        new TestUtils.SimpleTestDataset(allocator, target.uri()).createNewFragment(rowCount);
    Append append = Append.builder().fragments(Collections.singletonList(fragment)).build();
    return commit(new CommitBuilder(target), target.version(), append);
  }

  private Append append(int rowCount) {
    FragmentMetadata fragment =
        new TestUtils.SimpleTestDataset(allocator, uri).createNewFragment(rowCount);
    return Append.builder().fragments(Collections.singletonList(fragment)).build();
  }

  private static Delete deleteLastFragment(Dataset dataset) {
    int last = dataset.getFragments().size() - 1;
    long fragmentId = dataset.getFragments().get(last).getId();
    return Delete.builder()
        .updatedFragments(Collections.emptyList())
        .deletedFragmentIds(Collections.singletonList(fragmentId))
        .predicate("id >= 0")
        .build();
  }

  private static Dataset commit(CommitBuilder builder, long readVersion, Operation operation) {
    try (Transaction transaction =
        new Transaction.Builder().readVersion(readVersion).operation(operation).build()) {
      return builder.execute(transaction);
    }
  }

  private static void assertMessageContains(Throwable error, String expected) {
    assertTrue(error.getMessage().contains(expected), error.getMessage());
  }

  private static ReadSnapshot roundTrip(ReadSnapshot snapshot) throws Exception {
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    try (ObjectOutputStream out = new ObjectOutputStream(bytes)) {
      out.writeObject(snapshot);
    }
    try (ObjectInputStream in =
        new ObjectInputStream(new ByteArrayInputStream(bytes.toByteArray()))) {
      return (ReadSnapshot) in.readObject();
    }
  }
}
