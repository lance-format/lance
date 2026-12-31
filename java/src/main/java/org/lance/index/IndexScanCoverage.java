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
package org.lance.index;

import java.util.Optional;

/**
 * Whole-fragment coverage and overlay replay at the inspected version.
 *
 * <pre>{@code
 * Optional<IndexScanCoverage> coverage = stats.getCoverage();
 * Optional<Long> uncovered = coverage.flatMap(IndexScanCoverage::getUncoveredFragmentLiveRows);
 * Optional<Long> stale = coverage.map(IndexScanCoverage::getOverlayStaleRowSlots);
 * }</pre>
 */
public final class IndexScanCoverage {
  private final long coveredFragmentCount;
  private final Long uncoveredFragmentLiveRows;
  private final long overlayStaleRowSlots;

  private IndexScanCoverage(
      long coveredFragmentCount, Long uncoveredFragmentLiveRows, long overlayStaleRowSlots) {
    this.coveredFragmentCount = coveredFragmentCount;
    this.uncoveredFragmentLiveRows = uncoveredFragmentLiveRows;
    this.overlayStaleRowSlots = overlayStaleRowSlots;
  }

  /** Number of distinct current fragments referenced by the index. */
  public long getCoveredFragmentCount() {
    return coveredFragmentCount;
  }

  /**
   * Number of live rows in current fragments that no segment covers, if known. Updates written to a
   * new uncovered fragment count here. Overlay updates within a covered fragment are excluded.
   */
  public Optional<Long> getUncoveredFragmentLiveRows() {
    return Optional.ofNullable(uncoveredFragmentLiveRows);
  }

  /**
   * Number of distinct physical row slots requiring overlay replay in covered fragments. This
   * includes deleted slots, so adding it to {@link #getUncoveredFragmentLiveRows()} does not give a
   * live row count.
   */
  public long getOverlayStaleRowSlots() {
    return overlayStaleRowSlots;
  }
}
