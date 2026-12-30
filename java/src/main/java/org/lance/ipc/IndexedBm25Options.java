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
package org.lance.ipc;

import java.util.Objects;

/**
 * Immutable inputs for importing a planner's BM25 statistics on a worker.
 *
 * <pre>{@code
 * IndexedBm25Options options = IndexedBm25Options.builder()
 *     .indexName("text_idx").statistics(FtsGlobalStatistics.fromBytes(payload))
 *     .expectedSnapshotIdentity(producerIdentity).build();
 * }</pre>
 */
public final class IndexedBm25Options {
  private final String indexName;
  private final FtsGlobalStatistics statistics;
  private final String expectedSnapshotIdentity;
  private final int maxImportBytes;

  private IndexedBm25Options(Builder builder) {
    indexName = Objects.requireNonNull(builder.indexName, "indexName");
    if (indexName.isEmpty()) {
      throw new IllegalArgumentException("indexName must not be empty");
    }
    statistics = Objects.requireNonNull(builder.statistics, "statistics");
    expectedSnapshotIdentity =
        Objects.requireNonNull(builder.expectedSnapshotIdentity, "expectedSnapshotIdentity");
    maxImportBytes = builder.maxImportBytes;
  }

  /** Creates a builder with a default import budget of 64 MiB. */
  public static Builder builder() {
    return new Builder();
  }

  /** Returns the logical index selected by the planner. */
  public String getIndexName() {
    return indexName;
  }

  /** Returns the opaque statistics for the original query. */
  public FtsGlobalStatistics getStatistics() {
    return statistics;
  }

  /** Returns the immutable snapshot identity supplied by the producer. */
  public String getExpectedSnapshotIdentity() {
    return expectedSnapshotIdentity;
  }

  /** Returns the native import budget, in bytes. */
  public int getMaxImportBytes() {
    return maxImportBytes;
  }

  /** Builder for a checked statistics import. */
  public static final class Builder {
    private String indexName;
    private FtsGlobalStatistics statistics;
    private String expectedSnapshotIdentity;
    private int maxImportBytes = 64 * 1024 * 1024;

    private Builder() {}

    /** Selects the same named full-text index used during export. Required. */
    public Builder indexName(String indexName) {
      this.indexName = indexName;
      return this;
    }

    /** Supplies the global statistics exported for this query and snapshot. Required. */
    public Builder statistics(FtsGlobalStatistics statistics) {
      this.statistics = statistics;
      return this;
    }

    /** Supplies the producer's snapshot identity for comparison with the worker. Required. */
    public Builder expectedSnapshotIdentity(String expectedSnapshotIdentity) {
      this.expectedSnapshotIdentity = expectedSnapshotIdentity;
      return this;
    }

    /** Sets a positive byte budget for import, not a bound on total heap or candidate memory. */
    public Builder maxImportBytes(int maxImportBytes) {
      if (maxImportBytes <= 0) {
        throw new IllegalArgumentException("maxImportBytes must be positive");
      }
      this.maxImportBytes = maxImportBytes;
      return this;
    }

    /** Builds an immutable request. */
    public IndexedBm25Options build() {
      return new IndexedBm25Options(this);
    }
  }
}
