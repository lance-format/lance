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

import java.util.Optional;

/**
 * Caps on the size of each split planned by {@link LanceScanner#planSplits(SplitOptions)} or {@link
 * LanceScanner#planAggregateSplits(SplitOptions)}.
 *
 * <p>All caps must be positive. The general row and byte caps apply to every split. With no
 * applicable cap, each nonempty candidate fragment is one split.
 *
 * <p>Setting any indexed or unindexed cap separates fragments by scalar index coverage in manifest
 * order. A fragment is indexed if every index search selected for the scan filter covers it.
 * Fragments with overlays, unknown coverage or no applicable search use the unindexed caps. A
 * logical row ID mask makes all fragments use the unindexed caps because the worker applies the
 * filter to the masked rows. The caps do not bound the size of the mask. Filters on individual
 * aggregates do not affect coverage. Workers still apply the scan filter at the same dataset
 * version.
 *
 * <pre>{@code
 * SplitOptions caps = SplitOptions.builder()
 *     .maxRows(1_000_000)
 *     .maxBytes(256L << 20)
 *     .indexedMaxFragments(3_000)
 *     .unindexedMaxFragments(100)
 *     .unindexedMaxRows(100_000)
 *     .unindexedMaxBytes(64L << 20)
 *     .build();
 * }</pre>
 */
public final class SplitOptions {
  private final Optional<Long> maxRows;
  private final Optional<Long> maxBytes;
  private final Optional<Long> indexedMaxFragments;
  private final Optional<Long> unindexedMaxFragments;
  private final Optional<Long> unindexedMaxRows;
  private final Optional<Long> unindexedMaxBytes;

  private SplitOptions(Builder builder) {
    this.maxRows = builder.maxRows;
    this.maxBytes = builder.maxBytes;
    this.indexedMaxFragments = builder.indexedMaxFragments;
    this.unindexedMaxFragments = builder.unindexedMaxFragments;
    this.unindexedMaxRows = builder.unindexedMaxRows;
    this.unindexedMaxBytes = builder.unindexedMaxBytes;
  }

  /** Returns a builder with no caps. */
  public static Builder builder() {
    return new Builder();
  }

  /** Returns the most physical rows in a split, or empty for no row cap. */
  public Optional<Long> getMaxRows() {
    return maxRows;
  }

  /** Returns the cap on each split's estimated bytes, or empty for no byte cap. */
  public Optional<Long> getMaxBytes() {
    return maxBytes;
  }

  /** Returns the maximum number of fragments in an indexed split, or empty if unset. */
  public Optional<Long> getIndexedMaxFragments() {
    return indexedMaxFragments;
  }

  /** Returns the maximum number of fragments in an unindexed split, or empty if unset. */
  public Optional<Long> getUnindexedMaxFragments() {
    return unindexedMaxFragments;
  }

  /** Returns the physical row cap for unindexed splits, or empty if unset. */
  public Optional<Long> getUnindexedMaxRows() {
    return unindexedMaxRows;
  }

  /** Returns the estimated byte cap for unindexed splits, or empty if unset. */
  public Optional<Long> getUnindexedMaxBytes() {
    return unindexedMaxBytes;
  }

  /** Builder for split caps. */
  public static final class Builder {
    private Optional<Long> maxRows = Optional.empty();
    private Optional<Long> maxBytes = Optional.empty();
    private Optional<Long> indexedMaxFragments = Optional.empty();
    private Optional<Long> unindexedMaxFragments = Optional.empty();
    private Optional<Long> unindexedMaxRows = Optional.empty();
    private Optional<Long> unindexedMaxBytes = Optional.empty();

    private Builder() {}

    /**
     * Caps the physical rows in a split, deleted rows included.
     *
     * @param maxRows most physical rows in a split; must be positive
     * @return this builder
     */
    public Builder maxRows(long maxRows) {
      this.maxRows = Optional.of(maxRows);
      return this;
    }

    /**
     * Caps each split's share, prorated by physical rows, of the sizes of the base data files
     * holding a column the scan projects or filters on. The estimate excludes overlay files,
     * deletion files and separately stored Blob V2 payloads. Sizes come from the manifest without
     * file IO. A split holds at least one row, so its estimate can exceed this cap.
     *
     * @param maxBytes cap on each split's estimated bytes; must be positive
     * @return this builder
     */
    public Builder maxBytes(long maxBytes) {
      this.maxBytes = Optional.of(maxBytes);
      return this;
    }

    /**
     * Caps the number of fragments in a split covered by the filter's scalar indices.
     *
     * @param indexedMaxFragments a positive limit
     * @return this builder
     */
    public Builder indexedMaxFragments(long indexedMaxFragments) {
      this.indexedMaxFragments = Optional.of(indexedMaxFragments);
      return this;
    }

    /**
     * Caps the number of fragments in a split without confirmed index coverage.
     *
     * @param unindexedMaxFragments a positive limit
     * @return this builder
     */
    public Builder unindexedMaxFragments(long unindexedMaxFragments) {
      this.unindexedMaxFragments = Optional.of(unindexedMaxFragments);
      return this;
    }

    /**
     * Caps physical rows in an unindexed split, including deleted rows. This cap cannot exceed
     * {@link #maxRows} when both are set.
     *
     * @param unindexedMaxRows a positive limit
     * @return this builder
     */
    public Builder unindexedMaxRows(long unindexedMaxRows) {
      this.unindexedMaxRows = Optional.of(unindexedMaxRows);
      return this;
    }

    /**
     * Caps estimated bytes in an unindexed split. The single-row exception in {@link #maxBytes}
     * applies, and this cap cannot exceed that limit when both are set.
     *
     * @param unindexedMaxBytes a positive limit
     * @return this builder
     */
    public Builder unindexedMaxBytes(long unindexedMaxBytes) {
      this.unindexedMaxBytes = Optional.of(unindexedMaxBytes);
      return this;
    }

    /** Returns immutable split caps. */
    public SplitOptions build() {
      return new SplitOptions(this);
    }
  }
}
