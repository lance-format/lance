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
import org.lance.compaction.TaskData;
import org.lance.fragment.DataFile;
import org.lance.fragment.FragmentMergeResult;
import org.lance.operation.DataOverlay;
import org.lance.operation.Merge;

import org.apache.arrow.memory.RootAllocator;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayInputStream;
import java.io.ObjectInputStream;
import java.nio.file.Path;
import java.util.Base64;
import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.lance.FragmentOverlayRoundTripTest.overlayId;
import static org.lance.FragmentOverlayRoundTripTest.overlaySparse;
import static org.lance.FragmentOverlayRoundTripTest.serializeAndDeserialize;

/**
 * Post-fix tests covering {@link FragmentMetadata#getOverlays()}, Java serialization of {@link
 * TaskData} and {@link RewriteResult} with overlaid fragments, {@code readTransaction()} overlay
 * export, and the compaction guard against metadata that lost its overlays.
 */
public class FragmentOverlayMetadataTest {

  @Test
  void testOldMetadataStreamHasNoOverlays() throws Exception {
    // Serialized before FragmentMetadata stored overlays (4f29524c8).
    String legacy =
        "rO0ABXNyABpvcmcubGFuY2UuRnJhZ21lbnRNZXRhZGF0Ya5N2FskGPhkAgAKSQACaWRKAAxwaHlz"
            + "aWNhbFJvd3NMAAxjbHVzdGVyaW5nSWR0ABBMamF2YS9sYW5nL0xvbmc7TAAUY3JlYXRlZEF0VmVy"
            + "c2lvbk1ldGF0ACBMb3JnL2xhbmNlL2ZyYWdtZW50L1ZlcnNpb25NZXRhO0wADGRlbGV0aW9uRmls"
            + "ZXQAIUxvcmcvbGFuY2UvZnJhZ21lbnQvRGVsZXRpb25GaWxlO0wABWZpbGVzdAAQTGphdmEvdXRp"
            + "bC9MaXN0O0wAGGxhc3RVcGRhdGVkQXRWZXJzaW9uTWV0YXEAfgACTAAIbWV0YWRhdGF0AA9MamF2"
            + "YS91dGlsL01hcDtMABRyZWZlcmVuY2VkTGFuY2VGaWxlc3EAfgAETAAJcm93SWRNZXRhdAAeTG9y"
            + "Zy9sYW5jZS9mcmFnbWVudC9Sb3dJZE1ldGE7eHAAAAAHAAAAAAAAAA1wcHBzcgAfamF2YS51dGls"
            + "LkNvbGxlY3Rpb25zJEVtcHR5TGlzdHq4F7Q8p57eAgAAeHBwc3IAJWphdmEudXRpbC5Db2xsZWN0"
            + "aW9ucyRVbm1vZGlmaWFibGVNYXDxpaj+dPUHQgIAAUwAAW1xAH4ABXhwc3IAEWphdmEudXRpbC5I"
            + "YXNoTWFwBQfawcMWYNEDAAJGAApsb2FkRmFjdG9ySQAJdGhyZXNob2xkeHA/QAAAAAAAAHcIAAAA"
            + "EAAAAAB4cQB+AAlw";
    try (ObjectInputStream in =
        new ObjectInputStream(new ByteArrayInputStream(Base64.getDecoder().decode(legacy)))) {
      FragmentMetadata fragment = (FragmentMetadata) in.readObject();
      assertEquals(7, fragment.getId());
      assertEquals(13L, fragment.getPhysicalRows());
      assertTrue(fragment.getOverlays().isEmpty());
    }
  }

  @Test
  void testOverlaysSurviveTransport(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("overlays_transport").toString();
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
          Dataset withShared =
              overlayId(allocator, appended, appended.getFragments().get(0), 3, 100);
          Dataset withBoth =
              overlaySparse(allocator, withShared, withShared.getFragments().get(1))) {
        long sharedVersion = withShared.version();
        long sparseVersion = withBoth.version();

        FragmentMetadata sharedMeta = withBoth.getFragments().get(0).metadata();
        FragmentMetadata sparseMeta = withBoth.getFragments().get(1).metadata();
        assertEquals(1, sharedMeta.getOverlays().size());
        assertEquals(1, sparseMeta.getOverlays().size());

        DataOverlay.DataOverlayFile sharedOverlay = sharedMeta.getOverlays().get(0);
        DataOverlay.DataOverlayFile sparseOverlay = sparseMeta.getOverlays().get(0);
        // Referenced files include the base files first, then overlay files.
        // Each Java file owns its mutable arrays even when Rust borrows the same file.
        DataFile base = sharedMeta.getFiles().get(0);
        List<DataFile> referenced = sharedMeta.getReferencedLanceFiles();
        assertEquals(List.of(base, sharedOverlay.getDataFile()), referenced);
        assertNotSame(base.getFields(), referenced.get(0).getFields());
        assertNotSame(base.getColumnIndices(), referenced.get(0).getColumnIndices());
        assertTrue(sharedOverlay.getCoverage().isShared());
        assertFalse(sparseOverlay.getCoverage().isShared());
        assertThrows(
            UnsupportedOperationException.class, sharedOverlay.getCoverage().getBitmaps()::clear);
        List<byte[]> sparseBitmaps = sparseOverlay.getCoverage().getBitmaps();
        sparseBitmaps.set(0, sparseBitmaps.get(0));
        assertEquals(sharedVersion, sharedOverlay.getCommittedVersion());
        assertEquals(sparseVersion, sparseOverlay.getCommittedVersion());

        FragmentMetadata sharedRoundTripped = serializeAndDeserialize(sharedMeta);
        FragmentMetadata sparseRoundTripped = serializeAndDeserialize(sparseMeta);
        assertEquals(sharedMeta, sharedRoundTripped);
        assertEquals(sparseMeta, sparseRoundTripped);
        assertEquals(sharedMeta.hashCode(), sharedRoundTripped.hashCode());
        assertEquals(sparseMeta.hashCode(), sparseRoundTripped.hashCode());

        TaskData taskData = serializeAndDeserialize(new TaskData(List.of(sharedMeta, sparseMeta)));
        assertEquals(sharedMeta.getOverlays(), taskData.getFragments().get(0).getOverlays());
        assertEquals(sparseMeta.getOverlays(), taskData.getFragments().get(1).getOverlays());

        CompactionOptions options =
            CompactionOptions.builder()
                .withTargetRowsPerFragment(100)
                .withCompactionMode(CompactionMode.REENCODE)
                .build();
        CompactionPlan plan = Compaction.planCompaction(withBoth, options);
        assertEquals(1, plan.getCompactionTasks().size());
        CompactionTask task = serializeAndDeserialize(plan.getCompactionTasks().get(0));
        assertEquals(1, task.getTaskData().getFragments().get(0).getOverlays().size());
        assertEquals(1, task.getTaskData().getFragments().get(1).getOverlays().size());

        RewriteResult result = serializeAndDeserialize(task.execute(withBoth));
        assertEquals(1, result.getOriginalFragments().get(0).getOverlays().size());
        assertEquals(1, result.getOriginalFragments().get(1).getOverlays().size());
        assertTrue(result.getNewFragments().get(0).getOverlays().isEmpty());
      }
    }
  }

  @Test
  void testReadTransactionReturnsMergeOverlays(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("merge_read_txn_overlays").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.MergeColumnTestDataset fixture =
          new TestUtils.MergeColumnTestDataset(allocator, datasetPath);
      fixture.createEmptyDataset().close();
      try (Dataset appended = fixture.write(1, 10);
          Dataset overlaid =
              overlayId(allocator, appended, appended.getFragments().get(0), 3, 100)) {
        List<DataOverlay.DataOverlayFile> expectedOverlays =
            overlaid.getFragments().get(0).metadata().getOverlays();
        assertEquals(1, expectedOverlays.size());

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
            Dataset merged = new CommitBuilder(overlaid).execute(txn);
            Transaction readBack = merged.readTransaction().orElseThrow()) {
          Merge mergeOp = (Merge) readBack.operation();
          assertEquals(expectedOverlays, mergeOp.fragments().get(0).getOverlays());
        }
      }
    }
  }

  @Test
  void testCompactionRefusesMetadataThatLostOverlays(@TempDir Path tempDir) throws Exception {
    String datasetPath = tempDir.resolve("compact_refuse_stripped").toString();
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
          Dataset overlaid =
              overlayId(allocator, appended, appended.getFragments().get(0), 3, 100)) {
        CompactionOptions options =
            CompactionOptions.builder()
                .withTargetRowsPerFragment(100)
                .withCompactionMode(CompactionMode.REENCODE)
                .build();
        CompactionPlan plan = Compaction.planCompaction(overlaid, options);
        CompactionTask plannedTask = plan.getCompactionTasks().get(0);
        FragmentMetadata withOverlay = plannedTask.getTaskData().getFragments().get(0);
        FragmentMetadata secondFrag = plannedTask.getTaskData().getFragments().get(1);
        assertEquals(1, withOverlay.getOverlays().size());

        // Rebuild with the 10-arg constructor so referencedLanceFiles still lists the overlay file
        // while overlays is empty, simulating metadata sent by an older client.
        FragmentMetadata stripped =
            new FragmentMetadata(
                withOverlay.getId(),
                withOverlay.getFiles(),
                withOverlay.getPhysicalRows(),
                withOverlay.getDeletionFile(),
                withOverlay.getRowIdMeta(),
                withOverlay.getCreatedAtVersionMeta(),
                withOverlay.getLastUpdatedAtVersionMeta(),
                withOverlay.getReferencedLanceFiles(),
                withOverlay.getClusteringId(),
                withOverlay.getMetadata());

        CompactionTask tamperedTask =
            new CompactionTask(
                new TaskData(List.of(stripped, secondFrag)),
                plannedTask.getReadVersion(),
                plannedTask.getCompactionOptions());
        IllegalArgumentException executeErr =
            assertThrows(IllegalArgumentException.class, () -> tamperedTask.execute(overlaid));
        assertTrue(executeErr.getMessage().contains(String.valueOf(stripped.getId())));

        RewriteResult validResult = plannedTask.execute(overlaid);
        RewriteResult tamperedResult =
            new RewriteResult(
                validResult.getMetrics(),
                validResult.getNewFragments(),
                List.of(stripped, secondFrag),
                validResult.getReadVersion(),
                validResult.getRowAddrs(),
                validResult.getRepackedFragmentId(),
                validResult.getRepackedFiles());
        long versionBefore = overlaid.latestVersion();
        IllegalArgumentException commitErr =
            assertThrows(
                IllegalArgumentException.class,
                () ->
                    Compaction.commitCompaction(
                        overlaid, List.of(tamperedResult), plan.getCompactionOptions()));
        assertTrue(commitErr.getMessage().contains(String.valueOf(stripped.getId())));
        assertEquals(versionBefore, overlaid.latestVersion());
      }
    }
  }
}
