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

import java.util.Optional;

/**
 * Scheduling options shared by the native batch blob readers.
 *
 * <p>The I/O budget bounds planned physical reads. A single oversized request runs alone. It does
 * not bound byte arrays retained by Java consumers. Defaults come from the source store; for a
 * handle batch, the first non-null handle supplies those defaults.
 *
 * <pre>{@code
 * BlobReadOptions options = BlobReadOptions.builder()
 *     .withIoBufferSizeBytes(8 * 1024 * 1024)
 *     .withIoParallelism(2)
 *     .build();
 * }</pre>
 */
public final class BlobReadOptions {
  private static final BlobReadOptions DEFAULT = new BlobReadOptions(null, null, true);
  private final Long ioBufferSizeBytes;
  private final Integer ioParallelism;
  private final boolean preserveOrder;

  private BlobReadOptions(Long ioBufferSizeBytes, Integer ioParallelism, boolean preserveOrder) {
    this.ioBufferSizeBytes = ioBufferSizeBytes;
    this.ioParallelism = ioParallelism;
    this.preserveOrder = preserveOrder;
  }

  /** Use the stores' scheduling defaults and preserve request order. */
  public static BlobReadOptions defaults() {
    return DEFAULT;
  }

  /** Create a builder with store defaults and ordered output. */
  public static Builder builder() {
    return new Builder();
  }

  /** Return the optional positive byte budget for physical reads. */
  public Optional<Long> getIoBufferSizeBytes() {
    return Optional.ofNullable(ioBufferSizeBytes);
  }

  /** Return the optional positive maximum number of concurrent physical read plans. */
  public Optional<Integer> getIoParallelism() {
    return Optional.ofNullable(ioParallelism);
  }

  /** Whether results follow request order; request indices remain available in either mode. */
  public boolean getPreserveOrder() {
    return preserveOrder;
  }

  /** Configure optional native scheduling limits. Invalid limits are rejected before reading. */
  public static final class Builder {
    private Long ioBufferSizeBytes;
    private Integer ioParallelism;
    private boolean preserveOrder = true;

    private Builder() {}

    /** Set the positive physical-read byte budget. */
    public Builder withIoBufferSizeBytes(long bytes) {
      this.ioBufferSizeBytes = bytes;
      return this;
    }

    /** Set the positive maximum number of concurrent physical read plans. */
    public Builder withIoParallelism(int parallelism) {
      this.ioParallelism = parallelism;
      return this;
    }

    /** Choose ordered output or completion order, retaining original request indices. */
    public Builder withPreserveOrder(boolean preserveOrder) {
      this.preserveOrder = preserveOrder;
      return this;
    }

    /** Build immutable options; the Rust reader validates configured limits when opened. */
    public BlobReadOptions build() {
      return new BlobReadOptions(ioBufferSizeBytes, ioParallelism, preserveOrder);
    }
  }
}
