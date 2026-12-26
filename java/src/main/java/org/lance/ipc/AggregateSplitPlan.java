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

import org.lance.LanceException;
import org.lance.Utils;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.dictionary.Dictionary;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;

import java.io.IOException;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Coordinator state for a distributed aggregate. Only send workers the assignments, the dataset URI
 * and version, and the same scan options. Use the same Lance build on every node because
 * intermediate states are internal to the aggregate implementation.
 *
 * <p>This example runs a single worker locally on a dataset with one fragment.
 *
 * <pre>{@code
 * ScanOptions scan = new ScanOptions.Builder().substraitAggregate(aggregate).build();
 * try (LanceScanner scanner = dataset.newScan(scan);
 *      AggregateSplitPlan plan = scanner.planAggregateSplits(SplitOptions.builder().build())) {
 *   ArrowReader input = scanner.executeAggregateSplit(plan.getSplits().get(0));
 *   try (ArrowReader result = plan.merge(input)) {
 *     while (result.loadNextBatch()) {
 *       consume(result.getVectorSchemaRoot());
 *     }
 *   }
 * }
 * }</pre>
 *
 * <p>For multiple splits, feed all batches into one reader and call {@link #merge} once. Keep the
 * allocator open until all readers and the plan have closed.
 */
public final class AggregateSplitPlan implements AutoCloseable {
  private final BufferAllocator allocator;
  private final List<List<FragmentSlice>> splits;
  private long nativePlanHandle;
  private boolean closed;
  private int openingMerges;

  // Called from JNI before the plan handle is attached.
  private AggregateSplitPlan(BufferAllocator allocator, long[] assignments) {
    this.allocator = allocator;
    List<List<FragmentSlice>> decoded = LanceScanner.decodeSplits(assignments);
    decoded.replaceAll(List::copyOf);
    this.splits = List.copyOf(decoded);
  }

  /** Returns immutable assignments, one per {@link LanceScanner#executeAggregateSplit} call. */
  public synchronized List<List<FragmentSlice>> getSplits() {
    checkOpen();
    return splits;
  }

  /**
   * Returns the Arrow message schema for worker batches, for example for Arrow IPC transport.
   * Dictionary fields describe their values, while vectors in memory store indices.
   */
  public Schema getPartialSchema() {
    try (ArrowSchema schema = ArrowSchema.allocateNew(allocator)) {
      synchronized (this) {
        checkOpen();
        nativePartialSchema(schema.memoryAddress());
      }
      return Utils.fromFfi(schema, allocator);
    }
  }

  /**
   * Returns a reader of final results. Supply every worker batch exactly once, in any order.
   * Scheduling and retries belong to the caller. The schema cannot identify duplicate batches or
   * different queries with the same state types. If there are no splits, pass an empty reader with
   * {@link #getPartialSchema()}. Global counts are zero, other global aggregates are null and a
   * grouped query produces no rows.
   *
   * <p>Once export begins this method owns the input reader, including on failure. Do not close or
   * reuse it. The input may be read on a background thread. Close the returned reader even if a
   * worker fails during iteration. It can outlive this plan. Each merge takes a fresh input.
   *
   * @throws IllegalStateException if the plan is closed, leaving the input with the caller
   * @throws IllegalArgumentException if the input schema does not match the worker states
   */
  public ArrowReader merge(ArrowReader partials) {
    Preconditions.checkNotNull(partials, "partials");
    synchronized (this) {
      checkOpen();
      // Importing the stream calls into the reader, which may itself close this plan.
      openingMerges++;
    }
    try (ArrowArrayStream input = ArrowArrayStream.allocateNew(allocator);
        ArrowArrayStream output = ArrowArrayStream.allocateNew(allocator)) {
      StateReader states = new StateReader(allocator, partials);
      Data.exportArrayStream(allocator, states, input);
      try {
        // Arrow's C stream reports a generic error code if reading the schema fails.
        // Initialize it here so the caller retains the original Java exception.
        states.getVectorSchemaRoot();
        nativeMerge(input.memoryAddress(), output.memoryAddress());
        return LanceScanner.importStream(allocator, output);
      } finally {
        // The struct owns the producer until Rust moves it out and clears the callback.
        if (input.snapshot().release != 0) {
          input.release();
        }
      }
    } catch (IOException e) {
      throw new LanceException("Failed to open aggregate merge", e);
    } finally {
      synchronized (this) {
        if (--openingMerges == 0 && closed) {
          nativeClose();
        }
      }
    }
  }

  // The Arrow C stream sends its schema only once. Check each root before exporting
  // its buffers, including when an engine switches to another worker's reader.
  private static final class StateReader extends ArrowReader {
    private final ArrowReader source;
    private final Map<Long, Field> dictionaryFields = new HashMap<>();
    private Schema schema;
    private VectorSchemaRoot copiedRoot;

    StateReader(BufferAllocator allocator, ArrowReader source) {
      super(allocator);
      this.source = source;
    }

    @Override
    public VectorSchemaRoot getVectorSchemaRoot() throws IOException {
      VectorSchemaRoot root = source.getVectorSchemaRoot();
      if (schema == null) {
        schema = root.getSchema();
      } else if (!schema.getFields().equals(root.getSchema().getFields())) {
        throw new IOException("Aggregate split input schema changed between batches");
      }
      if (copiedRoot == null) {
        VectorSchemaRoot exportable = Utils.inAllocatorTree(root, allocator);
        if (exportable == root) {
          return root;
        }
        copiedRoot = exportable;
      }
      return copiedRoot;
    }

    @Override
    protected Schema readSchema() throws IOException {
      return getVectorSchemaRoot().getSchema();
    }

    @Override
    public boolean loadNextBatch() throws IOException {
      closeCopiedRoot();
      return source.loadNextBatch();
    }

    @Override
    public Dictionary lookup(long id) {
      Dictionary dictionary = source.lookup(id);
      Preconditions.checkArgument(dictionary != null, "Missing aggregate split dictionary %s", id);
      // The in-memory schema describes the indices only. A dictionary's values
      // may change between workers, but the type of those values must not.
      Field field = dictionary.getVector().getField();
      Field previous = dictionaryFields.putIfAbsent(id, field);
      Preconditions.checkArgument(
          previous == null
              || (previous.getType().equals(field.getType())
                  && previous.getChildren().equals(field.getChildren())),
          "Aggregate split dictionary %s changed type",
          id);
      return dictionary;
    }

    @Override
    public Set<Long> getDictionaryIds() {
      return source.getDictionaryIds();
    }

    @Override
    public long bytesRead() {
      return source.bytesRead();
    }

    @Override
    protected void closeReadSource() throws IOException {
      try {
        closeCopiedRoot();
      } finally {
        source.close();
      }
    }

    private void closeCopiedRoot() {
      if (copiedRoot != null) {
        copiedRoot.close();
        copiedRoot = null;
      }
    }
  }

  private void checkOpen() {
    Preconditions.checkState(!closed, "Aggregate split plan is closed");
  }

  /** Releases the coordinator plan. Already opened results keep their own execution state. */
  @Override
  public synchronized void close() {
    if (!closed) {
      closed = true;
      if (openingMerges == 0) {
        nativeClose();
      }
    }
  }

  private native void nativePartialSchema(long arrowSchemaAddress);

  private native void nativeMerge(long inputAddress, long outputAddress) throws IOException;

  private native void nativeClose();
}
