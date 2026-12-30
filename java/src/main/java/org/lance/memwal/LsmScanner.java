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
import org.lance.ipc.ColumnOrdering;
import org.lance.ipc.FullTextQuery;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.ipc.ArrowReader;

import java.io.Closeable;
import java.util.List;
import java.util.Optional;

/**
 * LSM-aware scanner covering all MemWAL data levels.
 *
 * <p>Results are deduplicated by primary key, always returning the newest version of each row
 * across the base table, selected SSTables, and (when created from a {@link ShardWriter}) that
 * writer's in-memory MemTables. Deleted keys are not returned.
 *
 * <p>The builder methods ({@link #project}, {@link #filter}, {@link #fullTextSearch}, {@link
 * #orderBy}, {@link #limit}, {@link #withRowAddress}, {@link #withMemtableGen}) mutate this scanner
 * and return it for chaining.
 */
public class LsmScanner implements Closeable {
  static {
    JniLoader.ensureLoaded();
  }

  private long nativeLsmScannerHandle;
  BufferAllocator allocator;
  private final LockManager lockManager = new LockManager();

  private LsmScanner() {}

  /**
   * Create a scanner from a dataset and shard snapshots.
   *
   * <p>The scanner does not include any active MemTable; use {@link ShardWriter#lsmScanner} for
   * read-your-writes consistency.
   *
   * @param dataset the base dataset to scan
   * @param shardSnapshots shard snapshots specifying the SSTables to include
   * @return an LSM scanner
   */
  public static LsmScanner fromSnapshots(Dataset dataset, List<ShardSnapshot> shardSnapshots) {
    Preconditions.checkNotNull(dataset, "dataset must not be null");
    Preconditions.checkNotNull(shardSnapshots, "shardSnapshots must not be null");
    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      LsmScanner scanner = createFromSnapshots(dataset, shardSnapshots);
      scanner.allocator = dataset.allocator();
      return scanner;
    }
  }

  static native LsmScanner createFromSnapshots(Dataset dataset, List<ShardSnapshot> shardSnapshots);

  /**
   * Create a scanner over the dataset's current version and every shard's latest flushed manifest.
   *
   * <p>The dataset must define an unenforced primary key. Rows still in a writer's active MemTable
   * or WAL are excluded; use {@link ShardWriter#lsmScanner} for read-your-writes consistency. This
   * is neither a checkout of a newer base version nor an atomic snapshot across shards. Recreate
   * the scanner to observe later flushes, and reopen the dataset to observe later base commits.
   *
   * <pre>{@code
   * try (LsmScanner scanner = LsmScanner.latest(dataset);
   *     ArrowReader reader = scanner.scanBatches()) {
   *   while (reader.loadNextBatch()) {
   *     // consume reader.getVectorSchemaRoot()
   *   }
   * }
   * }</pre>
   *
   * @param dataset the base dataset to scan
   * @return an LSM scanner over the base table and discovered flushed SSTables
   */
  public static LsmScanner latest(Dataset dataset) {
    Preconditions.checkNotNull(dataset, "dataset must not be null");
    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      LsmScanner scanner = nativeLatest(dataset);
      scanner.allocator = dataset.allocator();
      return scanner;
    }
  }

  private static native LsmScanner nativeLatest(Dataset dataset);

  /** Select specific columns to return. */
  public LsmScanner project(List<String> columns) {
    Preconditions.checkNotNull(columns, "columns must not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeLsmScannerHandle != 0, "LsmScanner is closed");
      nativeProject(columns);
      return this;
    }
  }

  private native void nativeProject(List<String> columns);

  /**
   * Set a SQL filter expression, for example {@code "value > 0.5"}.
   *
   * <p>An unquoted column name reads the column with exactly that name, or else the first one in
   * schema order that matches ignoring case. A dataset scan does the same, except that it only
   * matches SQL keywords such as {@code USER} exactly. Quote a name with double quotes or backticks
   * to only match it exactly here.
   *
   * <p>With columns {@code UserId} and {@code userid}, in that order, {@code UserId = 1} and {@code
   * USERID = 1} read {@code UserId}. Both used to read {@code userid}.
   *
   * <p>Unquoted struct children are still lowercased: {@code info.Score} reads {@code score}.
   *
   * <p>If {@code expr} fails to parse, an {@link IllegalArgumentException} is thrown and this
   * scanner becomes unusable — build a new scanner rather than retrying on this instance.
   *
   * @param expr a SQL filter expression
   * @return this scanner
   */
  public LsmScanner filter(String expr) {
    Preconditions.checkNotNull(expr, "expr must not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeLsmScannerHandle != 0, "LsmScanner is closed");
      nativeFilter(expr);
      return this;
    }
  }

  private native void nativeFilter(String expr);

  /**
   * Sort visible rows across this scanner's sources before applying the offset and limit.
   *
   * <p>Keys are compared in list order and must name whole top-level fields in the output, with
   * matching case. A {@link ColumnOrdering.Builder} defaults to ascending with nulls first. Include
   * a unique final key for deterministic ordering of ties. Ordering cannot be combined with a
   * full-text search.
   *
   * <pre>{@code
   * ColumnOrdering.Builder key = new ColumnOrdering.Builder();
   * key.setColumnName("id");
   * scanner.orderBy(List.of(key.build())).limit(10);
   * }</pre>
   *
   * @param orderings replacement sort keys, or an empty list to clear the ordering
   * @return this scanner
   * @throws IllegalArgumentException if a key is unknown; create a new scanner after this error
   */
  public LsmScanner orderBy(List<ColumnOrdering> orderings) {
    Preconditions.checkNotNull(orderings, "orderings must not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeLsmScannerHandle != 0, "LsmScanner is closed");
      nativeOrderBy(List.copyOf(orderings));
      return this;
    }
  }

  private native void nativeOrderBy(List<ColumnOrdering> orderings);

  /**
   * Find rows matching a full-text search query across the base table, SSTables, and any attached
   * in-memory MemTables.
   *
   * <p>The query must name its column(s). Calling this method again replaces the earlier query.
   * Each source computes local BM25 scores and results merge by descending {@code _score}, with
   * newer primary-key values and deletes suppressing stale hits. Combined-fields queries are not
   * supported when an in-memory source must execute them.
   *
   * <pre>{@code
   * try (LsmScanner scanner = LsmScanner.latest(dataset);
   *     ArrowReader hits =
   *         scanner.fullTextSearch(FullTextQuery.match("ocean", "name")).scanBatches()) {
   *   while (hits.loadNextBatch()) {
   *     // consume hits.getVectorSchemaRoot()
   *   }
   * }
   * }</pre>
   *
   * @param query the typed full-text query to execute
   * @return this scanner
   */
  public LsmScanner fullTextSearch(FullTextQuery query) {
    Preconditions.checkNotNull(query, "query must not be null");
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeLsmScannerHandle != 0, "LsmScanner is closed");
      nativeFullTextSearch(query);
      return this;
    }
  }

  private native void nativeFullTextSearch(FullTextQuery query);

  /** Limit the number of rows returned, optionally skipping {@code offset} rows first. */
  public LsmScanner limit(Optional<Long> limit, Optional<Long> offset) {
    Preconditions.checkNotNull(limit, "limit must not be null");
    Preconditions.checkNotNull(offset, "offset must not be null");
    limit.ifPresent(
        l -> Preconditions.checkArgument(l >= 0, "limit must not be negative, got %s", l));
    offset.ifPresent(
        o -> Preconditions.checkArgument(o >= 0, "offset must not be negative, got %s", o));
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeLsmScannerHandle != 0, "LsmScanner is closed");
      nativeLimit(limit, offset);
      return this;
    }
  }

  /** Limit the number of rows returned, optionally skipping {@code offset} rows first. */
  public LsmScanner limit(long limit, Optional<Long> offset) {
    return limit(Optional.of(limit), offset);
  }

  /** Limit the number of rows returned. */
  public LsmScanner limit(long limit) {
    return limit(limit, Optional.empty());
  }

  private native void nativeLimit(Optional<Long> limit, Optional<Long> offset);

  /** Include the {@code _rowaddr} internal column in results. */
  public LsmScanner withRowAddress() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeLsmScannerHandle != 0, "LsmScanner is closed");
      nativeWithRowAddress();
      return this;
    }
  }

  private native void nativeWithRowAddress();

  /** Include the {@code _memtable_gen} internal column in results. */
  public LsmScanner withMemtableGen() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      Preconditions.checkArgument(nativeLsmScannerHandle != 0, "LsmScanner is closed");
      nativeWithMemtableGen();
      return this;
    }
  }

  private native void nativeWithMemtableGen();

  /** Execute the scan and return a streaming reader over the merged results. */
  public ArrowReader scanBatches() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeLsmScannerHandle != 0, "LsmScanner is closed");
      try (ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
        nativeOpenStream(stream.memoryAddress());
        return Data.importArrayStream(allocator, stream);
      }
    }
  }

  private native void nativeOpenStream(long streamAddress);

  /** Return the row count without materializing all column data. */
  public long countRows() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeLsmScannerHandle != 0, "LsmScanner is closed");
      return nativeCountRows();
    }
  }

  private native long nativeCountRows();

  /**
   * Close the scanner and release native resources. If the scanner is already closed, invoking this
   * method has no effect.
   */
  @Override
  public void close() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      if (nativeLsmScannerHandle != 0) {
        releaseNativeLsmScanner(nativeLsmScannerHandle);
        nativeLsmScannerHandle = 0;
      }
    }
  }

  private native void releaseNativeLsmScanner(long handle);
}
