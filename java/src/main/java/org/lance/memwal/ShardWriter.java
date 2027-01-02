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
package org.lance.memwal;

import org.lance.Dataset;
import org.lance.JniLoader;
import org.lance.LockManager;
import org.lance.Utils;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.ipc.ArrowReader;

import java.io.Closeable;
import java.io.IOException;
import java.util.Collections;
import java.util.List;
import java.util.function.LongConsumer;

/**
 * Stateful writer for one MemWAL shard.
 *
 * <p>Obtain an instance via {@link Dataset#memWalWriter}. The writer must be closed when no longer
 * needed; using it inside a try-with-resources block is recommended:
 *
 * <pre>{@code
 * try (ShardWriter writer = dataset.memWalWriter(shardId)) {
 *   writer.put(reader, 64L * 1024 * 1024);
 *   writer.delete(keys);
 * }
 * }</pre>
 *
 * <p>Each put or delete buffers one call before submitting it as a single write. The default budget
 * is 256 MiB. It counts native copies of all input arrays (including non-key columns for deletes)
 * and batch structures. Producing the next batch and copying it can temporarily exceed the budget.
 * Reading stops without writing if the reader fails or the input exceeds the byte budget or either
 * MemTable limit (rows or batches).
 *
 * <p>{@link #close()} flushes pending data and releases native resources. Statistics must be read
 * before the writer is closed.
 */
public class ShardWriter implements Closeable {
  static {
    JniLoader.ensureLoaded();
  }

  private static final long DEFAULT_MAX_WRITE_BYTES = 256L * 1024 * 1024;

  private long nativeShardWriterHandle;
  private BufferAllocator allocator;
  private final LockManager lockManager = new LockManager();

  private ShardWriter() {}

  /**
   * Create a writer for {@code shardId} on the given dataset.
   *
   * @param dataset the dataset MemWAL has been initialized on
   * @param shardId UUID string identifying the write shard
   * @param config writer configuration; pass {@code null} to use the Lance default configuration
   * @return a new ShardWriter
   */
  public static ShardWriter create(Dataset dataset, String shardId, ShardWriterConfig config) {
    Preconditions.checkNotNull(dataset, "dataset must not be null");
    Preconditions.checkNotNull(shardId, "shardId must not be null");
    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      ShardWriter writer = createNative(dataset, shardId, config);
      writer.allocator = dataset.allocator();
      return writer;
    }
  }

  static native ShardWriter createNative(Dataset dataset, String shardId, ShardWriterConfig config);

  /** UUID string for this writer's shard. */
  public String shardId() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeShardWriterHandle != 0, "ShardWriter is closed");
      return nativeShardId();
    }
  }

  private native String nativeShardId();

  /**
   * Write data to the MemWAL with the default 256 MiB input budget.
   *
   * @see #put(ArrowReader, long)
   */
  public void put(ArrowReader reader) {
    put(reader, DEFAULT_MAX_WRITE_BYTES);
  }

  /**
   * Write data to the MemWAL in one call without splitting batches.
   *
   * <p>Send Decimal128 values for a Decimal32 or Decimal64 column of the same scale; they are
   * narrowed to the column type. A value outside the column precision throws {@link
   * IllegalArgumentException} before anything is written.
   *
   * <p>Null structs are rejected on a table of file version 2.0, which cannot store them.
   *
   * @param reader the source data, closed after reading
   * @param maxBytes positive input buffer budget in bytes for this call
   */
  public void put(ArrowReader reader, long maxBytes) {
    Preconditions.checkNotNull(reader, "reader must not be null");
    Preconditions.checkArgument(maxBytes > 0, "maxBytes must be positive, got %s", maxBytes);
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeShardWriterHandle != 0, "ShardWriter is closed");
      writeStream(reader, streamAddress -> nativePut(streamAddress, maxBytes));
    }
  }

  private native void nativePut(long streamAddress, long maxBytes);

  /**
   * Delete rows from the MemWAL by primary key.
   *
   * <p>Each batch in {@code reader} must carry this shard's primary key column(s); other columns
   * are ignored. Lance builds a tombstone row per key — the primary key plus {@code _tombstone =
   * true} and null in every other column — and appends it like an ordinary write. The tombstone is
   * the newest value for its key: it wins newest-per-PK resolution (suppressing the older real row)
   * and is then dropped from query results.
   *
   * <p>Only supported in memtable mode. Because a tombstone nulls every non-PK column, those
   * columns must be nullable in the base schema; deleting against a schema with a non-nullable
   * non-PK column errors. Deleting on a shard with no primary key columns also errors.
   *
   * <p>This overload uses the default 256 MiB input budget.
   *
   * @see #delete(ArrowReader, long)
   */
  public void delete(ArrowReader reader) {
    delete(reader, DEFAULT_MAX_WRITE_BYTES);
  }

  /**
   * Delete rows as in {@link #delete(ArrowReader)} with a custom input budget.
   *
   * @param reader the keys to delete, closed after reading
   * @param maxBytes positive input buffer budget in bytes for this call, including non-key columns
   */
  public void delete(ArrowReader reader, long maxBytes) {
    Preconditions.checkNotNull(reader, "reader must not be null");
    Preconditions.checkArgument(maxBytes > 0, "maxBytes must be positive, got %s", maxBytes);
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeShardWriterHandle != 0, "ShardWriter is closed");
      writeStream(reader, streamAddress -> nativeDelete(streamAddress, maxBytes));
    }
  }

  private void writeStream(ArrowReader reader, LongConsumer write) {
    try (ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
      BufferAllocator exportAllocator;
      try {
        exportAllocator = Utils.resolveExportAllocator(reader.getVectorSchemaRoot(), allocator);
      } catch (IOException e) {
        closeQuietly(reader, e);
        throw new RuntimeException("Failed to initialize ArrowReader schema root", e);
      } catch (RuntimeException | Error e) {
        closeQuietly(reader, e);
        throw e;
      }
      Data.exportArrayStream(exportAllocator, reader, stream);
      write.accept(stream.memoryAddress());
    }
  }

  private static void closeQuietly(ArrowReader reader, Throwable failure) {
    try {
      reader.close();
    } catch (Throwable suppressed) {
      failure.addSuppressed(suppressed);
    }
  }

  private native void nativeDelete(long streamAddress, long maxBytes);

  /** Return a snapshot of cumulative write statistics. */
  public WriteStats stats() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeShardWriterHandle != 0, "ShardWriter is closed");
      return nativeStats();
    }
  }

  private native WriteStats nativeStats();

  /** Return current statistics of the active MemTable. */
  public MemTableStats memtableStats() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeShardWriterHandle != 0, "ShardWriter is closed");
      return nativeMemtableStats();
    }
  }

  private native MemTableStats nativeMemtableStats();

  /**
   * Create an LSM scanner that includes this writer's active MemTable.
   *
   * <p>The scanner covers the latest version of the base table, the given SSTables, and the current
   * active MemTable, providing read-your-writes consistency. This writer's own shard is included
   * automatically.
   *
   * @param shardSnapshots snapshots of other shards to include
   * @return an LSM scanner
   */
  public LsmScanner lsmScanner(List<ShardSnapshot> shardSnapshots) {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeShardWriterHandle != 0, "ShardWriter is closed");
      LsmScanner scanner =
          nativeLsmScanner(shardSnapshots == null ? Collections.emptyList() : shardSnapshots);
      scanner.allocator = allocator;
      return scanner;
    }
  }

  /** Create an LSM scanner that includes this writer's active MemTable. */
  public LsmScanner lsmScanner() {
    return lsmScanner(Collections.emptyList());
  }

  private native LsmScanner nativeLsmScanner(List<ShardSnapshot> shardSnapshots);

  /**
   * Publish this shard's pending MemTable writes as SSTables and keep the writer open.
   *
   * <p>This freezes the active MemTable if it has data and waits for the SSTables outstanding at
   * that point to be recorded in the shard manifest. Concurrent writes can continue while this call
   * waits. An LSM reader using a fresh shard snapshot can see the published data. Ordinary dataset
   * scans read the base table.
   *
   * <pre>{@code
   * writer.put(reader);
   * writer.flush();
   * }</pre>
   *
   * @throws IllegalArgumentException if this writer is closed or runs in WAL-only mode
   * @throws IOException if an I/O error prevents the flush
   * @throws RuntimeException if the writer has been fenced or publication fails permanently
   */
  public void flush() throws IOException {
    long fence;
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeShardWriterHandle != 0, "ShardWriter is closed");
      fence = nativeFreezeActive();
    }
    // The fence owns its wait state. In particular, close can stop publication retries.
    awaitNativeFlush(fence);
  }

  private native long nativeFreezeActive() throws IOException;

  private static native void awaitNativeFlush(long fence) throws IOException;

  /**
   * Flush pending data and close the writer, releasing native resources. If the writer is already
   * closed, invoking this method has no effect.
   */
  @Override
  public void close() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      if (nativeShardWriterHandle != 0) {
        releaseNativeShardWriter(nativeShardWriterHandle);
        nativeShardWriterHandle = 0;
      }
    }
  }

  private native void releaseNativeShardWriter(long handle);
}
