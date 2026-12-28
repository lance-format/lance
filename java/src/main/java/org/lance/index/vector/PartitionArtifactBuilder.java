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
package org.lance.index.vector;

import org.lance.JniLoader;

import org.apache.arrow.c.ArrowArray;
import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.VectorSchemaRoot;

import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Writes encoded IVF-PQ partitions as a temporary artifact for whole-dataset V3 IVF_PQ index
 * creation.
 *
 * <p>Supply a dedicated, fresh URI with exclusive access until {@link #finish(String)} completes.
 * Each batch must contain:
 *
 * <ul>
 *   <li>{@code _rowid} ({@code UInt64}): scanned row IDs from the same dataset snapshot and column.
 *   <li>{@code __ivf_part_id} ({@code UInt32}): zero-based IDs strictly below {@code
 *       numPartitions}.
 *   <li>{@code __pq_code} ({@code FixedSizeList<UInt8, pqCodeWidth>}): non-null row-major codes
 *       before Lance transposition. For 4-bit PQ, pack two codeword IDs per byte with the even
 *       sub-vector in the low nibble and the odd sub-vector in the high nibble.
 * </ul>
 *
 * <p>Skip deleted, null, and non-finite vectors. Repeat {@code _rowid} for each eligible child of a
 * multivector row. Closing an unfinished writer drops staging state without publishing a manifest,
 * though bucket files already written may remain at the scratch URI. The caller owns cleanup after
 * index creation finishes or after abandoning an attempt.
 *
 * <pre>{@code
 * try (PartitionArtifactBuilder writer =
 *     PartitionArtifactBuilder.builder(uri, 3, 1).storageOptions(opts).open()) {
 *   for (VectorSchemaRoot batch : batches) {
 *     writer.appendBatch(batch);
 *   }
 *   List<String> files = writer.finish("metadata.json");
 * }
 * }</pre>
 */
public final class PartitionArtifactBuilder implements AutoCloseable {
  static {
    JniLoader.ensureLoaded();
  }

  private long nativePartitionArtifactBuilderHandle;

  private PartitionArtifactBuilder() {}

  /**
   * Create a builder configuration for a new partition artifact writer.
   *
   * @param uri non-blank scratch root URI separate from the dataset
   * @param numPartitions positive number of IVF partitions
   * @param pqCodeWidth positive byte width per encoded PQ vector
   * @return configuration builder
   */
  public static Builder builder(String uri, int numPartitions, int pqCodeWidth) {
    return new Builder(uri, numPartitions, pqCodeWidth);
  }

  /** Configuration builder for {@link PartitionArtifactBuilder}. */
  public static final class Builder {
    private final String uri;
    private final int numPartitions;
    private final int pqCodeWidth;
    private Map<String, String> storageOptions;
    private Integer flushWorkers;
    private boolean groupedPartitions;

    private Builder(String uri, int numPartitions, int pqCodeWidth) {
      Objects.requireNonNull(uri, "uri must not be null");
      if (uri.isBlank()) {
        throw new IllegalArgumentException("uri must be non-blank");
      }
      if (numPartitions <= 0) {
        throw new IllegalArgumentException("numPartitions must be positive: " + numPartitions);
      }
      if (pqCodeWidth <= 0) {
        throw new IllegalArgumentException("pqCodeWidth must be positive: " + pqCodeWidth);
      }
      this.uri = uri;
      this.numPartitions = numPartitions;
      this.pqCodeWidth = pqCodeWidth;
    }

    /**
     * Set static storage options used only for writing this artifact. The map is copied.
     *
     * @param storageOptions non-null storage options map
     * @return this builder
     */
    public Builder storageOptions(Map<String, String> storageOptions) {
      Objects.requireNonNull(storageOptions, "storageOptions must not be null");
      this.storageOptions = Map.copyOf(storageOptions);
      return this;
    }

    /**
     * Set the maximum number of concurrent bucket flush workers. Defaults to 8 when omitted.
     *
     * @param flushWorkers positive worker count
     * @return this builder
     */
    public Builder flushWorkers(int flushWorkers) {
      if (flushWorkers <= 0) {
        throw new IllegalArgumentException("flushWorkers must be positive: " + flushWorkers);
      }
      this.flushWorkers = flushWorkers;
      return this;
    }

    /**
     * Group consecutive partition IDs in the same bucket file instead of striping across files.
     *
     * @param groupedPartitions true to group adjacent partition IDs
     * @return this builder
     */
    public Builder groupedPartitions(boolean groupedPartitions) {
      this.groupedPartitions = groupedPartitions;
      return this;
    }

    /**
     * Open the native partition artifact writer.
     *
     * @return open writer
     * @throws IOException if resolving the artifact store fails
     */
    public PartitionArtifactBuilder open() throws IOException {
      PartitionArtifactBuilder writer = new PartitionArtifactBuilder();
      writer.nativeOpen(
          uri, numPartitions, pqCodeWidth, storageOptions, flushWorkers, groupedPartitions);
      return writer;
    }
  }

  /**
   * Append one Arrow batch of encoded partition rows.
   *
   * <p>All batch vectors with an allocator must share one root allocator. The caller retains
   * ownership of {@code batch} and must close it after use. Input validation failures leave the
   * writer usable for another batch; a bucket write failure ends the build.
   *
   * @param batch non-null batch containing {@code _rowid}, {@code __ivf_part_id}, and {@code
   *     __pq_code}
   * @throws IOException if writing fails
   */
  public synchronized void appendBatch(VectorSchemaRoot batch) throws IOException {
    checkOpen();
    Objects.requireNonNull(batch, "batch must not be null");
    BufferAllocator allocator = null;
    for (FieldVector vector : batch.getFieldVectors()) {
      BufferAllocator vectorAllocator = vector.getAllocator();
      if (vectorAllocator == null) {
        continue;
      }
      BufferAllocator root = vectorAllocator.getRoot();
      if (allocator == null) {
        allocator = root;
      } else if (root != allocator) {
        throw new IllegalArgumentException(
            "Partition artifact batch vectors must share the same root allocator. Column '"
                + vector.getName()
                + "' uses a different root");
      }
    }
    if (allocator == null) {
      throw new IllegalArgumentException(
          "Partition artifact batch must contain at least one allocated vector");
    }
    try (ArrowArray array = ArrowArray.allocateNew(allocator);
        ArrowSchema schema = ArrowSchema.allocateNew(allocator)) {
      try {
        Data.exportVectorSchemaRoot(allocator, batch, null, array, schema);
        nativeAppendBatch(array.memoryAddress(), schema.memoryAddress());
      } finally {
        if (array.snapshot().release != 0) {
          array.release();
        }
        if (schema.snapshot().release != 0) {
          schema.release();
        }
      }
    }
  }

  /**
   * Finish all bucket files, publish {@code manifest.json}, and release the writer.
   *
   * @param metadataFile caller-owned metadata file name recorded in the manifest
   * @return relative paths starting with {@code manifest.json} followed by nonempty bucket files
   * @throws IOException if flushing or manifest publication fails
   */
  public synchronized List<String> finish(String metadataFile) throws IOException {
    return finishInternal(metadataFile, null);
  }

  /**
   * Finish all bucket files, publish {@code manifest.json} with a total loss value, and release the
   * writer.
   *
   * @param metadataFile caller-owned metadata file name recorded in the manifest
   * @param totalLoss finite sum of assignment losses
   * @return relative paths starting with {@code manifest.json} followed by nonempty bucket files
   * @throws IOException if flushing or manifest publication fails
   */
  public synchronized List<String> finish(String metadataFile, double totalLoss)
      throws IOException {
    return finishInternal(metadataFile, Double.valueOf(totalLoss));
  }

  private List<String> finishInternal(String metadataFile, Double totalLoss) throws IOException {
    checkOpen();
    Objects.requireNonNull(metadataFile, "metadataFile must not be null");
    return nativeFinish(metadataFile, totalLoss);
  }

  /** Release the writer without calling {@link #finish(String)}. Idempotent. */
  @Override
  public synchronized void close() {
    if (nativePartitionArtifactBuilderHandle != 0) {
      nativeClose();
    }
  }

  private void checkOpen() {
    if (nativePartitionArtifactBuilderHandle == 0) {
      throw new IllegalStateException("Partition artifact builder is closed");
    }
  }

  private native void nativeOpen(
      String uri,
      int numPartitions,
      int pqCodeWidth,
      Map<String, String> storageOptions,
      Integer flushWorkers,
      boolean groupedPartitions)
      throws IOException;

  private native void nativeAppendBatch(long batchAddress, long schemaAddress) throws IOException;

  private native List<String> nativeFinish(String metadataFile, Double totalLoss)
      throws IOException;

  private native void nativeClose();
}
