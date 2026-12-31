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

import java.util.List;
import java.util.Optional;

/**
 * Read-only statistics for a named index at the version inspected by {@link
 * org.lance.Dataset#getIndexScanStatistics(String)}. For example, {@code stats.getDetailsJson()}
 * returns the recorded configuration shared by all segments when available.
 */
public final class IndexScanStatistics {
  private final long datasetVersion;
  private final String indexName;
  private final String detailsJson;
  private final IndexScanCoverage coverage;
  private final List<IndexScanSegmentStatistics> segments;

  private IndexScanStatistics(
      long datasetVersion,
      String indexName,
      String detailsJson,
      IndexScanCoverage coverage,
      List<IndexScanSegmentStatistics> segments) {
    this.datasetVersion = datasetVersion;
    this.indexName = indexName;
    this.detailsJson = detailsJson;
    this.coverage = coverage;
    this.segments = List.copyOf(segments);
  }

  /** Dataset snapshot used for all measurements. */
  public long getDatasetVersion() {
    return datasetVersion;
  }

  /** Logical index name. */
  public String getIndexName() {
    return indexName;
  }

  /** Configuration as JSON, absent when unknown or different across segments. */
  public Optional<String> getDetailsJson() {
    return Optional.ofNullable(detailsJson);
  }

  /** Fragment coverage and overlay replay, absent when segment coverage cannot be established. */
  public Optional<IndexScanCoverage> getCoverage() {
    return Optional.ofNullable(coverage);
  }

  /** All registered segments in manifest order. */
  public List<IndexScanSegmentStatistics> getSegments() {
    return segments;
  }
}
