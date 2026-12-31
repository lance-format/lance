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
package org.lance.operation;

import org.lance.CommitBuilder;
import org.lance.Dataset;
import org.lance.FragmentMetadata;
import org.lance.TestUtils;
import org.lance.Transaction;
import org.lance.fragment.VersionMeta;

import org.apache.arrow.memory.RootAllocator;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;

public class RewriteTest extends OperationTestBase {

  @ParameterizedTest
  @ValueSource(strings = {"inline", "largeString", "largeJson"})
  void testRewrite(String scenario, @TempDir Path tempDir) {
    String datasetPath = tempDir.resolve("testRewrite").toString();
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      TestUtils.SimpleTestDataset testDataset =
          new TestUtils.SimpleTestDataset(allocator, datasetPath);
      dataset = testDataset.createEmptyDataset();

      // First, append some data
      int rowCount = 20;
      FragmentMetadata fragmentMeta1 = testDataset.createNewFragment(rowCount);
      FragmentMetadata fragmentMeta2 = testDataset.createNewFragment(rowCount);

      try (Transaction appendTxn =
          new Transaction.Builder()
              .readVersion(dataset.version())
              .operation(
                  Append.builder().fragments(Arrays.asList(fragmentMeta1, fragmentMeta2)).build())
              .build()) {
        try (Dataset datasetWithData = new CommitBuilder(dataset).execute(appendTxn)) {
          assertEquals(2, datasetWithData.version());
          assertEquals(rowCount * 2, datasetWithData.countRows());

          // Now create a rewrite operation
          List<RewriteGroup> groups = new ArrayList<>();

          // Create a rewrite group with old fragments and new fragments
          List<FragmentMetadata> oldFragments = new ArrayList<>();
          oldFragments.add(fragmentMeta1);

          List<FragmentMetadata> newFragments = new ArrayList<>();
          // A completed record precedes the one that can exhaust the batch.
          newFragments.add(testDataset.createNewFragment(rowCount / 2));
          FragmentMetadata newFragmentMeta = testDataset.createNewFragment(rowCount / 2);
          // Use distinct values for adjacent parameters with the same erased type.
          // The transaction carries the inline version bytes as opaque metadata.
          String created = scenario.equals("largeJson") ? "255,".repeat(1024 * 1024) + "1" : "1";
          // Exercise modified UTF-8 in an external string.
          String value =
              scenario.equals("largeString") ? "🚀\0" + "x".repeat(4 * 1024 * 1024) : "small";
          newFragmentMeta =
              new FragmentMetadata(
                  newFragmentMeta.getId(),
                  newFragmentMeta.getFiles(),
                  newFragmentMeta.getPhysicalRows(),
                  null,
                  null,
                  new VersionMeta("{\"inline\":[" + created + "]}"),
                  new VersionMeta("{\"inline\":[2]}"),
                  newFragmentMeta.getReferencedLanceFiles(),
                  null,
                  Map.of("key", value));
          newFragments.add(newFragmentMeta);

          RewriteGroup group =
              RewriteGroup.builder().oldFragments(oldFragments).newFragments(newFragments).build();

          groups.add(group);

          // Create and commit the rewrite transaction
          try (Transaction rewriteTxn =
              new Transaction.Builder()
                  .readVersion(datasetWithData.version())
                  .operation(Rewrite.builder().groups(groups).build())
                  .build()) {
            try (Dataset rewrittenDataset = new CommitBuilder(datasetWithData).execute(rewriteTxn);
                Transaction readBack = rewrittenDataset.readTransaction().orElseThrow()) {
              RewriteGroup result = ((Rewrite) readBack.operation()).groups().get(0);
              assertEquals(oldFragments.get(0).getFiles(), result.oldFragments().get(0).getFiles());
              assertEquals(newFragments.size(), result.newFragments().size());
              for (int i = 0; i < newFragments.size(); i++) {
                FragmentMetadata expected = newFragments.get(i);
                FragmentMetadata actual = result.newFragments().get(i);
                assertEquals(expected.getFiles(), actual.getFiles());
                assertEquals(expected.getMetadata(), actual.getMetadata());
                assertEquals(expected.getCreatedAtVersionMeta(), actual.getCreatedAtVersionMeta());
                assertEquals(
                    expected.getLastUpdatedAtVersionMeta(), actual.getLastUpdatedAtVersionMeta());
              }
              assertEquals(3, rewrittenDataset.version());
              // The row count should remain the same since we're just rewriting
              assertEquals(rowCount * 2, rewrittenDataset.countRows());
            }
          }
        }
      }
    }
  }
}
