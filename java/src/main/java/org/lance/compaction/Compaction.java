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
package org.lance.compaction;

import org.lance.Dataset;
import org.lance.JniLoader;
import org.lance.LockManager;

import com.google.common.base.Preconditions;

import java.util.List;
import java.util.Optional;

/** The entrypoint of distributed compaction-related methods. */
public class Compaction {
  static {
    JniLoader.ensureLoaded();
  }

  public static CompactionPlan planCompaction(
      Dataset dataset, CompactionOptions compactionOptions) {
    return plan(dataset, null, compactionOptions);
  }

  /**
   * Plan the compaction of explicitly chosen, mutually disjoint fragment groups, which need not be
   * adjacent in the manifest. The caller chooses the groups; Lance selects and binds the work.
   *
   * <p>Inside a group the ordinary rules of {@link #planCompaction(Dataset, CompactionOptions)}
   * apply: a fragment under the target compacts with its group, one over the target is left alone
   * unless deletions, overlays or dead columns call for rewriting it by itself, candidates are
   * split at index boundaries and by output size, and a lone fragment that would only gain from
   * neighbours is not rewritten. Several small fragments of one group compact together even when
   * their total stays under the target. Fragments of different groups never share a task.
   *
   * <p>Outputs replace exactly the selected sources; every other fragment keeps its id, files and
   * metadata, and the outputs take fresh ids at the end of the manifest, as any compaction does.
   * The plan executes and commits like the one from {@link #planCompaction(Dataset,
   * CompactionOptions)}.
   *
   * <p>Groups with {@link CompactionGroup#withOutputProperties(Long, java.util.Map) output
   * properties} require a Java binding that understands those properties on every executing worker.
   *
   * <p>The plan is refused before anything is written when a group is empty or not in ascending id
   * order, or names a fragment that is absent from the dataset, named by another group, or listed
   * in {@link CompactionOptions#getExcludedFragmentIds()}. When compaction remaps indices (see
   * {@link CompactionOptions#getDeferIndexRemap()}), a fragment covered by an index this build
   * cannot read is held back instead of refusing the plan: it is left out of every task, and the
   * rest of its group and every other group still plan. {@code maxSourceFragments}, {@code
   * maxSourceRows} and {@code maxSourceBytes} bound the selected tasks, in group order. Only
   * rewrites are planned: {@code scope} and {@code maxDataFilesPerFragment} are not consulted.
   *
   * @param dataset the dataset to plan against
   * @param groups the groups to plan, in the order their tasks are selected
   * @param compactionOptions the compaction options
   * @return the compaction plan
   */
  public static CompactionPlan planCompactionGroups(
      Dataset dataset, List<CompactionGroup> groups, CompactionOptions compactionOptions) {
    Preconditions.checkNotNull(groups, "groups must not be null");
    for (CompactionGroup group : groups) {
      Preconditions.checkNotNull(group, "groups must not contain null");
    }
    return plan(dataset, groups, compactionOptions);
  }

  private static CompactionPlan plan(
      Dataset dataset, List<CompactionGroup> groups, CompactionOptions compactionOptions) {
    Preconditions.checkNotNull(dataset);
    Preconditions.checkNotNull(compactionOptions);

    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      return nativePlanCompaction(
          dataset,
          compactionOptions.getTargetRowsPerFragment(),
          compactionOptions.getMaxRowsPerGroup(),
          compactionOptions.getMaxBytesPerFile(),
          compactionOptions.getMinBytesPerFile(),
          compactionOptions.getMaterializeDeletions(),
          compactionOptions.getMaterializeDeletionsThreshold(),
          compactionOptions.getNumThreads(),
          compactionOptions.getBatchSize(),
          compactionOptions.getDeferIndexRemap(),
          compactionOptions.getCompactionMode(),
          compactionOptions.getBinaryCopyReadBatchBytes(),
          compactionOptions.getMaxSourceFragments(),
          compactionOptions.getMaxSourceRows(),
          compactionOptions.getMaxSourceBytes(),
          compactionOptions.getExcludedFragmentIds(),
          compactionOptions.getDataStorageVersion(),
          compactionOptions.getSourceBudgetMode(),
          compactionOptions.getMaxDataFilesPerFragment(),
          compactionOptions.getScope(),
          compactionOptions.getDataCacheBytes(),
          compactionOptions.getIoBufferSize(),
          groups);
    }
  }

  public static CompactionMetrics commitCompaction(
      Dataset dataset, List<RewriteResult> rewriteResults, CompactionOptions compactionOptions) {
    Preconditions.checkNotNull(dataset);
    Preconditions.checkNotNull(rewriteResults);
    Preconditions.checkNotNull(compactionOptions);
    return nativeCommitCompaction(
        dataset,
        rewriteResults,
        compactionOptions.getTargetRowsPerFragment(),
        compactionOptions.getMaxRowsPerGroup(),
        compactionOptions.getMaxBytesPerFile(),
        compactionOptions.getMaterializeDeletions(),
        compactionOptions.getMaterializeDeletionsThreshold(),
        compactionOptions.getNumThreads(),
        compactionOptions.getBatchSize(),
        compactionOptions.getDeferIndexRemap(),
        compactionOptions.getCompactionMode(),
        compactionOptions.getBinaryCopyReadBatchBytes(),
        compactionOptions.getMaxSourceFragments(),
        compactionOptions.getMaxSourceRows(),
        compactionOptions.getMaxSourceBytes(),
        compactionOptions.getExcludedFragmentIds());
  }

  /**
   * Java wrapper around the raw commit-compaction JNI call. It acquires the dataset read lock so
   * the native call cannot race with {@link Dataset#close()}; keep the raw native method private so
   * no caller can bypass this lock.
   */
  public static CompactionMetrics nativeCommitCompaction(
      Dataset dataset,
      List<RewriteResult> rewriteResults,
      Optional<Long> targetRowsPerFragment,
      Optional<Long> maxRowsPerGroup,
      Optional<Long> maxBytesPerFile,
      Optional<Boolean> materializeDeletions,
      Optional<Float> materializeDeletionsThreshold,
      Optional<Long> numThreads,
      Optional<Long> batchSize,
      Optional<Boolean> deferIndexRemap,
      Optional<String> compactionMode,
      Optional<Long> binaryCopyReadBatchBytes,
      Optional<Long> maxSourceFragments,
      Optional<Long> maxSourceRows,
      Optional<Long> maxSourceBytes,
      List<Long> excludedFragmentIds) {
    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      return commitCompactionNative(
          dataset,
          rewriteResults,
          targetRowsPerFragment,
          maxRowsPerGroup,
          maxBytesPerFile,
          materializeDeletions,
          materializeDeletionsThreshold,
          numThreads,
          batchSize,
          deferIndexRemap,
          compactionMode,
          binaryCopyReadBatchBytes,
          maxSourceFragments,
          maxSourceRows,
          maxSourceBytes,
          excludedFragmentIds);
    }
  }

  private static native CompactionMetrics commitCompactionNative(
      Dataset dataset,
      List<RewriteResult> rewriteResults,
      Optional<Long> targetRowsPerFragment,
      Optional<Long> maxRowsPerGroup,
      Optional<Long> maxBytesPerFile,
      Optional<Boolean> materializeDeletions,
      Optional<Float> materializeDeletionsThreshold,
      Optional<Long> numThreads,
      Optional<Long> batchSize,
      Optional<Boolean> deferIndexRemap,
      Optional<String> compactionMode,
      Optional<Long> binaryCopyReadBatchBytes,
      Optional<Long> maxSourceFragments,
      Optional<Long> maxSourceRows,
      Optional<Long> maxSourceBytes,
      List<Long> excludedFragmentIds);

  private static native CompactionPlan nativePlanCompaction(
      Dataset dataset,
      Optional<Long> targetRowsPerFragment,
      Optional<Long> maxRowsPerGroup,
      Optional<Long> maxBytesPerFile,
      Optional<Long> minBytesPerFile,
      Optional<Boolean> materializeDeletions,
      Optional<Float> materializeDeletionsThreshold,
      Optional<Long> numThreads,
      Optional<Long> batchSize,
      Optional<Boolean> deferIndexRemap,
      Optional<String> compactionMode,
      Optional<Long> binaryCopyReadBatchBytes,
      Optional<Long> maxSourceFragments,
      Optional<Long> maxSourceRows,
      Optional<Long> maxSourceBytes,
      List<Long> excludedFragmentIds,
      Optional<String> dataStorageVersion,
      Optional<String> sourceBudgetMode,
      Optional<Long> maxDataFilesPerFragment,
      Optional<String> scope,
      Optional<Long> dataCacheBytes,
      Optional<Long> ioBufferSize,
      List<CompactionGroup> groups);
}
