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

import org.lance.ipc.FragmentSlice;

/**
 * Per-fragment statistics for planning scans on a dataset snapshot. All arrays are in manifest
 * order and align with the IDs in {@link #getFragmentStatistics()}.
 *
 * <pre>{@code
 * FragmentPlanningStatistics planning = dataset.getFragmentPlanningStatistics();
 * FragmentStatistics fragments = planning.getFragmentStatistics();
 * if (fragments.size() > 0 && planning.getRowSplitSupported()[0]) {
 *   int fragmentId = fragments.getIds()[0];
 *   long physicalRows = planning.getPhysicalRowCounts()[0];
 *   FragmentSlice slice = new FragmentSlice(fragmentId, 0, physicalRows);
 * }
 * }</pre>
 */
public final class FragmentPlanningStatistics {
  private final FragmentStatistics fragmentStatistics;
  private final long[] physicalRowCounts;
  private final long[] dataFileSizes;
  private final boolean[] rowSplitSupported;

  FragmentPlanningStatistics(
      FragmentStatistics fragmentStatistics,
      long[] physicalRowCounts,
      long[] dataFileSizes,
      boolean[] rowSplitSupported) {
    this.fragmentStatistics = fragmentStatistics;
    this.physicalRowCounts = physicalRowCounts;
    this.dataFileSizes = dataFileSizes;
    this.rowSplitSupported = rowSplitSupported;
  }

  /** Fragment IDs, logical row counts and data-file counts from the same snapshot. */
  public FragmentStatistics getFragmentStatistics() {
    return fragmentStatistics;
  }

  /**
   * Manifest physical row counts before deletions, or -1 when a count or the manifest's writer
   * version is absent. Deleted rows retain their physical offsets. Check {@link
   * #getRowSplitSupported()} before planning {@link FragmentSlice} ranges from these counts.
   */
  public long[] getPhysicalRowCounts() {
    return physicalRowCounts;
  }

  /**
   * Total base data-file bytes per fragment (excluding overlays and deletion files), or -1 when any
   * base file size is unknown or the sum exceeds {@link Long#MAX_VALUE}. No file IO is performed.
   */
  public long[] getDataFileSizes() {
    return dataFileSizes;
  }

  /**
   * Whether the snapshot storage format permits physical row selection and the fragment's row count
   * can be used to plan slices without file IO. Query options such as vector and full-text search
   * can still disallow slices.
   */
  public boolean[] getRowSplitSupported() {
    return rowSplitSupported;
  }
}
