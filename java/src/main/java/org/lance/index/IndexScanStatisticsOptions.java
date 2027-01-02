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

/**
 * Controls storage reads for {@link org.lance.Dataset#getIndexScanStatistics(String,
 * IndexScanStatisticsOptions)}. All options default to false. The default inspection only reads the
 * pinned manifest.
 *
 * <pre>{@code
 * IndexScanStatisticsOptions options =
 *     IndexScanStatisticsOptions.builder().includeFtsStats(true).build();
 * }</pre>
 */
public final class IndexScanStatisticsOptions {
  private final boolean includeSegmentStats;
  private final boolean includeFtsStats;

  private IndexScanStatisticsOptions(Builder builder) {
    this.includeSegmentStats = builder.includeSegmentStats;
    this.includeFtsStats = builder.includeFtsStats;
  }

  /** Whether to allow additional reads to verify segment coverage. */
  public boolean isIncludeSegmentStats() {
    return includeSegmentStats;
  }

  /** Whether to collect full-text corpus statistics. */
  public boolean isIncludeFtsStats() {
    return includeFtsStats;
  }

  /** Start with manifest-only inspection. */
  public static Builder builder() {
    return new Builder();
  }

  /** Builder for {@link IndexScanStatisticsOptions}. */
  public static final class Builder {
    private boolean includeSegmentStats;
    private boolean includeFtsStats;

    private Builder() {}

    /**
     * Resolve fragment reuse and verify segment coverage where supported. This may open index
     * files, inspect IVF models and read partitions to verify coverage of legacy vector indices.
     * Full-text corpus statistics are controlled independently by {@link #includeFtsStats}.
     */
    public Builder includeSegmentStats(boolean includeSegmentStats) {
      this.includeSegmentStats = includeSegmentStats;
      return this;
    }

    /**
     * Read document footers, token dictionaries and posting lengths for full-text corpus
     * statistics.
     */
    public Builder includeFtsStats(boolean includeFtsStats) {
      this.includeFtsStats = includeFtsStats;
      return this;
    }

    /** Return an immutable set of inspection options. */
    public IndexScanStatisticsOptions build() {
      return new IndexScanStatisticsOptions(this);
    }
  }
}
