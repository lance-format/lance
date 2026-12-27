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

import org.apache.arrow.util.Preconditions;

import java.util.Optional;

/**
 * Experimental: worker-local read options for {@link LanceScanner#scanPartialState}. Unset options
 * keep the scanner defaults. These options are never encoded in the state, so workers can read the
 * same state with different settings.
 *
 * <pre>{@code
 * PartialScanOptions options = new PartialScanOptions.Builder()
 *     .batchSize(1024)
 *     .lateMaterialization(
 *         MaterializationStyle.allEarlyExcept(Collections.singletonList("image")))
 *     .build();
 * }</pre>
 */
public final class PartialScanOptions {
  private final Optional<Long> batchSize;
  private final Optional<Integer> batchReadahead;
  private final Optional<Integer> fragmentReadahead;
  private final Optional<Long> ioBufferSize;
  private final Optional<MaterializationStyle> lateMaterialization;

  private PartialScanOptions(Builder builder) {
    this.batchSize = builder.batchSize;
    this.batchReadahead = builder.batchReadahead;
    this.fragmentReadahead = builder.fragmentReadahead;
    this.ioBufferSize = builder.ioBufferSize;
    this.lateMaterialization = builder.lateMaterialization;
  }

  /** Returns the maximum rows per batch, or empty for the scanner default. */
  public Optional<Long> getBatchSize() {
    return batchSize;
  }

  /** Returns the number of batches to read ahead, or empty for the scanner default. */
  public Optional<Integer> getBatchReadahead() {
    return batchReadahead;
  }

  /** Returns the number of fragments to read concurrently, or empty for the scanner default. */
  public Optional<Integer> getFragmentReadahead() {
    return fragmentReadahead;
  }

  /** Returns the I/O buffer size in bytes, or empty for the scanner default. */
  public Optional<Long> getIoBufferSize() {
    return ioBufferSize;
  }

  /** Returns the materialization policy, or empty for the scanner's heuristic. */
  public Optional<MaterializationStyle> getLateMaterialization() {
    return lateMaterialization;
  }

  /** Builder for worker-local read options. */
  public static final class Builder {
    private Optional<Long> batchSize = Optional.empty();
    private Optional<Integer> batchReadahead = Optional.empty();
    private Optional<Integer> fragmentReadahead = Optional.empty();
    private Optional<Long> ioBufferSize = Optional.empty();
    private Optional<MaterializationStyle> lateMaterialization = Optional.empty();

    /** Creates a builder with no options set. */
    public Builder() {}

    /**
     * Sets the maximum rows per batch, as {@link ScanOptions.Builder#batchSize}.
     *
     * @param batchSize maximum rows per batch
     * @return this builder
     */
    public Builder batchSize(long batchSize) {
      this.batchSize = Optional.of(batchSize);
      return this;
    }

    /**
     * Sets the number of batches to read ahead, as {@link ScanOptions.Builder#batchReadahead}.
     *
     * @param batchReadahead number of batches to read ahead
     * @return this builder
     */
    public Builder batchReadahead(int batchReadahead) {
      this.batchReadahead = Optional.of(batchReadahead);
      return this;
    }

    /**
     * Sets the number of fragments to read concurrently, as {@link
     * ScanOptions.Builder#fragmentReadahead}.
     *
     * @param fragmentReadahead number of fragments to read ahead
     * @return this builder
     */
    public Builder fragmentReadahead(int fragmentReadahead) {
      this.fragmentReadahead = Optional.of(fragmentReadahead);
      return this;
    }

    /**
     * Sets the memory reserved for buffering storage I/O, as {@link
     * ScanOptions.Builder#ioBufferSize}.
     *
     * @param ioBufferSize I/O buffer size in bytes
     * @return this builder
     */
    public Builder ioBufferSize(long ioBufferSize) {
      this.ioBufferSize = Optional.of(ioBufferSize);
      return this;
    }

    /**
     * Overrides the scanner's materialization heuristic, as {@link
     * ScanOptions.Builder#lateMaterialization}. Column names are resolved against the encoded
     * snapshot. {@link MaterializationStyle#heuristic()} keeps the scanner default.
     *
     * @param lateMaterialization materialization policy
     * @return this builder
     */
    public Builder lateMaterialization(MaterializationStyle lateMaterialization) {
      this.lateMaterialization =
          Optional.of(Preconditions.checkNotNull(lateMaterialization, "lateMaterialization"));
      return this;
    }

    /** Returns immutable read options. */
    public PartialScanOptions build() {
      return new PartialScanOptions(this);
    }
  }
}
