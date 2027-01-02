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

import org.lance.cleanup.CleanupExplanation;
import org.lance.cleanup.CleanupPolicy;
import org.lance.cleanup.CleanupRule;
import org.lance.cleanup.RemovalStats;
import org.lance.ipc.LanceScanner;

import org.apache.arrow.memory.RootAllocator;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFilePermission;
import java.time.Duration;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class CleanupTest {
  @Test
  public void testCleanupRetentionPolicy(@TempDir Path tempDir) {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture =
          new TestUtils.SimpleTestDataset(allocator, tempDir.toString());
      fixture.createEmptyDataset().close();
      fixture.write(1, 10).close();
      fixture.write(2, 10).close();
      try (Dataset dataset = fixture.write(3, 10)) {
        assertEquals(
            0L, dataset.cleanup(new CleanupPolicy()).explain().getStats().getOldVersions());
        CleanupOperation cleanup =
            dataset.cleanup(
                new CleanupPolicy(
                    List.of(
                        CleanupRule.keepOne(Duration.ofHours(1), Duration.ofDays(2)),
                        CleanupRule.keepOne(Duration.ofDays(1), Duration.ofDays(7)),
                        CleanupRule.removeAll(Duration.ofDays(30)))));
        assertEquals(0L, cleanup.explain().getStats().getOldVersions());
        assertEquals(0L, cleanup.execute().getOldVersions());
        CleanupOperation expire =
            dataset.cleanup(new CleanupPolicy(List.of(CleanupRule.removeAll(Duration.ZERO))));
        assertEquals(3L, expire.explain().getStats().getOldVersions());
        assertEquals(4, dataset.listVersions().size());
        assertEquals(3L, expire.execute().getOldVersions());
        assertEquals(1, dataset.listVersions().size());
        assertEquals(0L, expire.execute().getOldVersions());
        for (List<CleanupRule> invalid :
            List.of(
                List.<CleanupRule>of(),
                List.of(
                    CleanupRule.keepOne(Duration.ofHours(1), Duration.ofDays(2)),
                    CleanupRule.keepOne(Duration.ofDays(1), Duration.ofDays(2))),
                List.of(
                    CleanupRule.removeAll(Duration.ofDays(30)),
                    CleanupRule.keepOne(Duration.ofHours(1), Duration.ofDays(2))))) {
          CleanupOperation bad = dataset.cleanup(new CleanupPolicy(invalid));
          Assertions.assertThrows(RuntimeException.class, bad::explain);
          Assertions.assertThrows(RuntimeException.class, bad::execute);
        }
      }
    }
  }

  @Test
  public void testCleanupKeepOnePer(@TempDir Path tempDir) {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture =
          new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("thinning").toString());
      fixture.createEmptyDataset().close();
      fixture.write(1, 10).close();
      fixture.write(2, 10).close();
      try (Dataset dataset = fixture.write(3, 10)) {
        CleanupOperation recent =
            dataset
                .cleanup(CleanupPolicy.builder().build())
                .withKeepOne(Duration.ofDays(1), Duration.ofDays(2));
        assertEquals(0L, recent.explain().getStats().getOldVersions());
        CleanupPolicy policy =
            CleanupPolicy.builder()
                .withBeforeTimestampMillis(
                    System.currentTimeMillis() - Duration.ofDays(7).toMillis())
                .build();
        CleanupOperation cleanup =
            dataset.cleanup(policy).withKeepOne(Duration.ofDays(365L * 10_000), Duration.ofDays(2));
        assertEquals(0L, cleanup.explain().getStats().getOldVersions());
        assertEquals(4, dataset.listVersions().size());
        assertEquals(0L, cleanup.execute().getOldVersions());
        assertEquals(
            List.of(1L, 2L, 3L, 4L),
            dataset.listVersions().stream().map(Version::getId).collect(Collectors.toList()));
        CleanupOperation expireAll =
            dataset
                .cleanup(
                    CleanupPolicy.builder()
                        .withBeforeTimestampMillis(System.currentTimeMillis() + 1000)
                        .build())
                .withKeepOne(Duration.ofDays(1), Duration.ofDays(2));
        assertEquals(3L, expireAll.explain().getStats().getOldVersions());
        assertEquals(3L, expireAll.execute().getOldVersions());
        assertEquals(1, dataset.listVersions().size());
        Assertions.assertThrows(
            IllegalArgumentException.class,
            () -> dataset.cleanup(policy).withKeepOne(Duration.ZERO, Duration.ofDays(2)));
        Assertions.assertThrows(
            IllegalArgumentException.class,
            () -> dataset.cleanup(policy).withKeepOne(Duration.ofNanos(1), Duration.ofDays(2)));
      }
    }
  }

  @Test
  public void testCleanupThinningRequiresTwoDays(@TempDir Path tempDir) {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture =
          new TestUtils.SimpleTestDataset(allocator, tempDir.resolve("unsupported").toString());
      try (Dataset dataset = fixture.createEmptyDataset()) {
        CleanupOperation cleanup =
            dataset
                .cleanup(CleanupPolicy.builder().build())
                .withKeepOne(Duration.ofDays(1), Duration.ofDays(1));
        RuntimeException error = Assertions.assertThrows(RuntimeException.class, cleanup::explain);
        assertTrue(error.getMessage().contains("older_than must be at least 2 days"));
        Assertions.assertThrows(RuntimeException.class, cleanup::execute);
        assertEquals(1, dataset.listVersions().size());
      }
    }
  }

  @Test
  public void testCleanupBeforeVersion(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("test_dataset_for_cleanup").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      testDataset.createEmptyDataset().close();

      testDataset.write(1, 10).close();
      testDataset.write(2, 10).close();

      try (Dataset dataset = testDataset.write(3, 10)) {
        Assertions.assertThrows(
            IllegalArgumentException.class,
            () ->
                dataset
                    .cleanup(CleanupPolicy.builder().build())
                    .withDeleteConcurrency(-1L)
                    .execute());
        RemovalStats stats =
            dataset.cleanupWithPolicy(CleanupPolicy.builder().withBeforeVersion(3L).build());
        assertEquals(2L, stats.getOldVersions());
        assertFalse(stats.isBytesRemovedEstimate());
        assertEquals(0L, stats.getDataFilesRemoved());
        assertEquals(2L, stats.getTransactionFilesRemoved());
        assertEquals(0L, stats.getIndexFilesRemoved());
        assertEquals(0L, stats.getDeletionFilesRemoved());
      }
    }
  }

  @Test
  public void testCleanupRetainVersions(@TempDir Path tempDir) {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture =
          new TestUtils.SimpleTestDataset(allocator, tempDir.toString());
      fixture.createEmptyDataset().close();
      fixture.write(1, 10).close();
      fixture.write(2, 10).close();
      try (Dataset dataset = fixture.write(3, 10)) {
        CleanupPolicy keepAll = CleanupPolicy.builder().withRetainVersions(Long.MAX_VALUE).build();
        assertEquals(0L, dataset.cleanup(keepAll).explain().getStats().getOldVersions());

        CleanupOperation cleanup =
            dataset.cleanup(CleanupPolicy.builder().withRetainVersions(2).build());
        assertEquals(2L, cleanup.explain().getStats().getOldVersions());
        assertEquals(4L, dataset.getVersionCount());

        // Removing v3 between preview and execution makes v2 the second newest version.
        dataset.cleanupWithPolicy(CleanupPolicy.builder().withVersions(List.of(3L)).build());
        assertEquals(1L, cleanup.execute().getOldVersions());
        assertEquals(
            List.of(2L, 4L),
            dataset.listVersions().stream().map(Version::getId).collect(Collectors.toList()));
        assertEquals(0L, cleanup.explain().getStats().getOldVersions());
        assertEquals(0L, cleanup.execute().getOldVersions());
      }
    }
  }

  @Test
  public void testCleanupRetainVersionsWithRemoveAll(@TempDir Path tempDir) {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture =
          new TestUtils.SimpleTestDataset(allocator, tempDir.toString());
      fixture.createEmptyDataset().close();
      fixture.write(1, 2).close();
      try (Dataset dataset = fixture.write(2, 2)) {
        CleanupPolicy.Builder keepTwo = CleanupPolicy.builder().withRetainVersions(2);
        CleanupPolicy afterThirtyDays =
            keepTwo.withRules(List.of(CleanupRule.removeAll(Duration.ofDays(30)))).build();
        assertEquals(0L, dataset.cleanup(afterThirtyDays).execute().getOldVersions());

        CleanupPolicy immediately =
            keepTwo.withRules(List.of(CleanupRule.removeAll(Duration.ZERO))).build();
        assertEquals(1L, dataset.cleanup(immediately).execute().getOldVersions());
        assertEquals(
            List.of(2L, 3L),
            dataset.listVersions().stream().map(Version::getId).collect(Collectors.toList()));
      }
    }
  }

  @Test
  public void testCleanupRetainVersionsWithKeepOne() {
    // v1 and v2 share a UTC day more than two days before v4, the sampling anchor.
    Path path =
        Path.of("..", "test_data", "v0.24.1", "legacy_ivf_pq_4bit_unpacked_appended")
            .toAbsolutePath();
    try (Dataset dataset = Dataset.open().uri(path.toString()).build()) {
      CleanupRule daily = CleanupRule.keepOne(Duration.ofDays(1), Duration.ofDays(2));
      CleanupPolicy.Builder policy = CleanupPolicy.builder().withRules(List.of(daily));

      // Protected versions do not compete for the daily sample, so v1 survives on its own.
      CleanupPolicy retainThree = policy.withRetainVersions(3).build();
      assertEquals(0L, dataset.cleanup(retainThree).explain().getStats().getOldVersions());

      CleanupPolicy retainTwo = policy.withRetainVersions(2).build();
      CleanupExplanation explanation = dataset.cleanup(retainTwo).explain();
      assertEquals(1L, explanation.getStats().getOldVersions());
      assertTrue(
          explanation.getCandidateFiles().stream()
              .anyMatch(file -> file.getPath().endsWith("_versions/1.manifest")));
    }
  }

  @Test
  public void testCleanupRetainVersionsWithTimestamp(@TempDir Path tempDir) throws Exception {
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset fixture =
          new TestUtils.SimpleTestDataset(allocator, tempDir.toString());
      fixture.createEmptyDataset().close();
      // Each truncation leaves the preceding version as the only reference to its data file.
      try (Dataset dataset = fixture.write(1, 2)) {
        dataset.truncateTable();
      }
      try (Dataset dataset = fixture.write(3, 3)) {
        dataset.truncateTable();
        CleanupPolicy.Builder keepTwo = CleanupPolicy.builder().withRetainVersions(2);
        CleanupPolicy beforeEpoch = keepTwo.withBeforeTimestampMillis(0L).build();
        assertEquals(0L, dataset.cleanup(beforeEpoch).execute().getOldVersions());

        long afterLatest = dataset.getVersion().getDataTime().toInstant().toEpochMilli() + 1;
        CleanupPolicy policy = keepTwo.withBeforeTimestampMillis(afterLatest).build();
        RemovalStats stats = dataset.cleanup(policy).execute();
        assertEquals(3L, stats.getOldVersions());
        assertEquals(1L, stats.getDataFilesRemoved());
        assertEquals(
            List.of(4L, 5L),
            dataset.listVersions().stream().map(Version::getId).collect(Collectors.toList()));
        assertEquals(0L, dataset.countRows());
        try (Dataset retained = dataset.checkoutVersion(4);
            LanceScanner scanner = retained.newScan()) {
          fixture.validateScanResults(retained, scanner, 3, 3, 0);
        }
      }
    }
  }

  @Test
  public void testCleanupRetainVersionsValidation() {
    Assertions.assertThrows(
        IllegalArgumentException.class, () -> CleanupPolicy.builder().withRetainVersions(0));
    Assertions.assertThrows(
        IllegalArgumentException.class, () -> CleanupPolicy.builder().withRetainVersions(-1));
    Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> CleanupPolicy.builder().withBeforeVersion(3).withRetainVersions(2).build());
    Assertions.assertThrows(
        IllegalArgumentException.class,
        () -> CleanupPolicy.builder().withRetainVersions(2).withBeforeVersion(3).build());
  }

  @Test
  public void testCleanupSpecificVersions(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("test_dataset_for_cleanup").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      testDataset.createEmptyDataset().close();

      testDataset.write(1, 10).close();
      testDataset.write(2, 10).close();

      try (Dataset dataset = testDataset.write(3, 10)) {
        assertEquals(4, dataset.listVersions().size());

        RemovalStats stats =
            dataset.cleanupWithPolicy(CleanupPolicy.builder().withVersions(List.of(2L)).build());

        assertEquals(1L, stats.getOldVersions());
        assertEquals(3, dataset.listVersions().size());
        assertTrue(dataset.listVersions().stream().noneMatch(version -> version.getId() == 2L));
      }
    }
  }

  @Test
  public void testExplainCleanupBeforeVersion(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("test_dataset_for_cleanup").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      testDataset.createEmptyDataset().close();

      testDataset.write(1, 10).close();
      testDataset.write(2, 10).close();

      try (Dataset dataset = testDataset.write(3, 10)) {
        CleanupPolicy policy = CleanupPolicy.builder().withBeforeVersion(3L).build();
        CleanupOperation cleanup =
            dataset.cleanup(policy).withDeleteConcurrency(0L).withDeleteRateLimit(0L);
        CleanupExplanation explanation = cleanup.explain();

        assertEquals(2L, explanation.getStats().getOldVersions());
        assertEquals(2L, explanation.getStats().getTransactionFilesRemoved());
        assertTrue(explanation.getStats().getBytesRemoved() > 0);
        assertTrue(explanation.getReadVersion() > 0);
        assertTrue(explanation.getCandidateFiles().size() > 0);
        assertTrue(explanation.getReferencedBranches().isEmpty());

        List<Version> versions = dataset.listVersions();
        assertEquals(4, versions.size());

        RemovalStats stats = cleanup.withDeleteConcurrency(2L).withDeleteRateLimit(100L).execute();
        assertEquals(explanation.getStats().getOldVersions(), stats.getOldVersions());
      }
    }
  }

  @Test
  public void testCleanupBeforeTimestamp(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("test_dataset_for_cleanup").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      testDataset.createEmptyDataset().close();

      testDataset.write(1, 10).close();

      Thread.sleep(100L);
      long beforeTs = System.currentTimeMillis();

      testDataset.write(2, 10).close();

      try (Dataset dataset = testDataset.write(3, 10)) {
        CleanupPolicy.Builder byTime = CleanupPolicy.builder().withBeforeTimestampMillis(beforeTs);
        CleanupPolicy keepThree = byTime.withRetainVersions(3).build();
        CleanupPolicy keepOne = byTime.withRetainVersions(1).build();
        assertEquals(1L, dataset.cleanup(keepThree).explain().getStats().getOldVersions());
        assertEquals(2L, dataset.cleanup(keepOne).explain().getStats().getOldVersions());

        RemovalStats stats =
            dataset.cleanupWithPolicy(
                CleanupPolicy.builder().withBeforeTimestampMillis(beforeTs).build());
        assertEquals(2L, stats.getOldVersions());
      }
    }
  }

  @Test
  public void testCleanupTaggedVersion(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("test_dataset_for_cleanup").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      testDataset.createEmptyDataset().close();

      Dataset ds = testDataset.write(1, 10);
      ds.tags().create("tag-2", 2L);

      testDataset.write(2, 10).close();

      try (Dataset dataset = testDataset.write(3, 10)) {
        // cleanup with tag-2 should throw exception
        Assertions.assertThrows(
            RuntimeException.class,
            () ->
                dataset.cleanupWithPolicy(
                    CleanupPolicy.builder()
                        .withErrorIfTaggedOldVersions(true)
                        .withBeforeVersion(3L)
                        .build()));

        // cleanup with tag-2 should not throw exception when set errorIfTaggedOldVersions to false
        RemovalStats stats =
            dataset.cleanupWithPolicy(
                CleanupPolicy.builder()
                    .withErrorIfTaggedOldVersions(false)
                    .withBeforeVersion(3L)
                    .build());
        assertEquals(1L, stats.getOldVersions());

        // The version with tag-2 should not be cleaned up
        Assertions.assertEquals("tag-2", dataset.tags().list().get(0).getName());
      }
    }
  }

  @Test
  public void testExplainCleanupWithMaxCandidateFiles(@TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("test_dataset_for_cleanup").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      testDataset.createEmptyDataset().close();

      testDataset.write(1, 10).close();
      testDataset.write(2, 10).close();

      try (Dataset dataset = testDataset.write(3, 10)) {
        CleanupPolicy policy = CleanupPolicy.builder().withBeforeVersion(3L).build();
        CleanupExplanation full = dataset.cleanup(policy).explain();
        assertTrue(full.getCandidateFiles().size() > 1);
        assertEquals(1000L, full.getCandidateFileLimit());

        CleanupExplanation truncated = dataset.cleanup(policy).withMaxCandidateFiles(1L).explain();
        assertEquals(1L, truncated.getCandidateFileLimit());
        assertEquals(1, truncated.getCandidateFiles().size());
        assertTrue(truncated.isCandidateFilesTruncated());
        assertTrue(!truncated.getWarnings().isEmpty());
        // Aggregate stats stay accurate even when the per-file list is truncated.
        assertEquals(full.getStats().getOldVersions(), truncated.getStats().getOldVersions());

        Assertions.assertThrows(
            IllegalArgumentException.class,
            () -> dataset.cleanup(policy).withMaxCandidateFiles(0L));
      }
    }
  }

  @Test
  public void testCleanupWithRateLimit(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("test_dataset_for_cleanup").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      testDataset.createEmptyDataset().close();
      testDataset.write(1, 100).close();
      testDataset.write(2, 100).close();
      try (Dataset dataset = testDataset.write(3, 100)) {
        List<Version> versions = dataset.listVersions();
        assertEquals(4, versions.size());
        long beforeTimestampMillis =
            versions.get(versions.size() - 1).getDataTime().toInstant().toEpochMilli() + 1;
        long start = System.nanoTime();
        RemovalStats stats =
            dataset
                .cleanup(
                    CleanupPolicy.builder()
                        .withBeforeTimestampMillis(beforeTimestampMillis)
                        .withDeleteRateLimit(100L)
                        .build())
                .withDeleteConcurrency(2L)
                .withDeleteRateLimit(1L)
                .execute();
        long elapsed = System.nanoTime() - start;

        assertEquals(3L, stats.getOldVersions());
        assertTrue(stats.getBytesRemoved() > 0);
        assertTrue(elapsed >= Duration.ofSeconds(2).toNanos());
      }
    }
  }

  @Test
  public void testFailedDeletesReachesJavaAcrossJni(@TempDir Path tempDir) throws Exception {
    // Best-effort deletion makes failedDeletes the only programmatic signal that cleanup
    // returned normally without removing everything it identified. Asserting it is zero on
    // a successful run would prove nothing: the six-argument constructor defaults it to
    // zero, so a JNI projection that dropped the field would still pass. The value has to
    // be non-zero, which means a delete has to genuinely fail.
    //
    // Removing a file needs write permission on its parent, so making _transactions
    // read-only fails exactly those deletes while the manifest deletes still succeed.
    String datasetPath = tempDir.resolve("test_dataset_for_failed_deletes").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);

      testDataset.createEmptyDataset().close();
      testDataset.write(1, 10).close();
      testDataset.write(2, 10).close();

      Path transactions = Path.of(datasetPath, "_transactions");
      assertTrue(Files.isDirectory(transactions), "expected a _transactions directory");
      Set<PosixFilePermission> original = Files.getPosixFilePermissions(transactions);

      // Every write lands a transaction file, so the directory stays writable until the
      // last version is committed and only then becomes read-only.
      try (Dataset dataset = testDataset.write(3, 10)) {
        Files.setPosixFilePermissions(
            transactions,
            EnumSet.of(PosixFilePermission.OWNER_READ, PosixFilePermission.OWNER_EXECUTE));
        try {
          // Root ignores these bits, so confirm deletion is really blocked before relying
          // on it; otherwise this asserts nothing and should skip rather than fail.
          Path probe = transactions.resolve("permission-probe");
          boolean blocked;
          try {
            Files.createFile(probe);
            Files.deleteIfExists(probe);
            blocked = false;
          } catch (IOException expected) {
            blocked = true;
          }
          Assumptions.assumeTrue(blocked, "filesystem permissions do not block deletion here");

          RemovalStats stats =
              dataset.cleanupWithPolicy(CleanupPolicy.builder().withBeforeVersion(3L).build());

          // The call returns normally rather than throwing, and reports what it could not
          // remove. Both halves matter: the old behaviour discarded the whole sweep.
          assertTrue(
              stats.getFailedDeletes() > 0,
              "expected the blocked transaction deletes to be counted, got "
                  + stats.getFailedDeletes());
          assertTrue(stats.getOldVersions() > 0, "the sweep must continue past a failed delete");
        } finally {
          Files.setPosixFilePermissions(transactions, original);
        }
      }
    }
  }

  @Test
  public void testRemovalStatsCarriesFailedDeletes() {
    RemovalStats stats = new RemovalStats(1L, 2L, 3L, 4L, 5L, 6L, 7L);
    assertEquals(7L, stats.getFailedDeletes());

    // The pre-existing six-argument constructor stays source compatible and defaults to
    // zero, so callers that predate best-effort deletion keep compiling.
    assertEquals(0L, new RemovalStats(1L, 2L, 3L, 4L, 5L, 6L).getFailedDeletes());
  }
}
