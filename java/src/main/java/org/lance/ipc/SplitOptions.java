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
 * <p>With neither cap, each candidate fragment is one split. A cap must be positive.
 *
 * <pre>{@code
 * SplitOptions caps = SplitOptions.builder().maxRows(1_000_000).maxBytes(256L << 20).build();
 * }</pre>
 */
public final class SplitOptions {
  private final Optional<Long> maxRows;
  private final Optional<Long> maxBytes;

  private SplitOptions(Builder builder) {
    this.maxRows = builder.maxRows;
    this.maxBytes = builder.maxBytes;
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

  /** Builder for split caps. */
  public static final class Builder {
    private Optional<Long> maxRows = Optional.empty();
    private Optional<Long> maxBytes = Optional.empty();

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

    /** Returns immutable split caps. */
    public SplitOptions build() {
      return new SplitOptions(this);
    }
  }
}
