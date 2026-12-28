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
package org.lance.delta;

import org.lance.Dataset;
import org.lance.JniLoader;
import org.lance.LockManager;
import org.lance.Transaction;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.ipc.ArrowReader;

import java.io.Closeable;
import java.io.IOException;
import java.util.List;

/**
 * A view of differences between two versions of a dataset.
 *
 * <p>Created by {@link DatasetDeltaBuilder}. Provides methods to list transactions and stream
 * inserted, updated, or upserted rows between two versions.
 */
public class DatasetDelta implements Closeable {
  static {
    JniLoader.ensureLoaded();
  }

  /** Native handle to the Rust DatasetDelta. */
  private long nativeDeltaHandle;

  /** Base dataset used to compute the delta. Also used for Transaction conversion. */
  private Dataset dataset;

  private final LockManager lockManager = new LockManager();

  private DatasetDelta() {}

  /**
   * List transactions between begin_version + 1 and end_version (inclusive).
   *
   * @return list of transactions
   */
  public List<Transaction> listTransactions() {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDeltaHandle != 0, "DatasetDelta is closed");
      return nativeListTransactions();
    }
  }

  private native List<Transaction> nativeListTransactions();

  /** Stream inserted rows with all user columns. See {@link #getInsertedRows(DeltaScanOptions)}. */
  public ArrowReader getInsertedRows() throws IOException {
    return getInsertedRows(DeltaScanOptions.builder().build());
  }

  /**
   * Stream rows inserted in the range and still present at the end version.
   *
   * <p>Values come from the end snapshot. The reader always includes {@code _rowid}, {@code
   * _row_created_at_version}, and {@code _row_last_updated_at_version}.
   *
   * <pre>{@code
   * DeltaScanOptions options = DeltaScanOptions.builder().columns(List.of("id")).build();
   * try (ArrowReader reader = delta.getInsertedRows(options)) {
   *   // Read the selected columns.
   * }
   * }</pre>
   *
   * @param options scan options for this read only
   * @return a reader that the caller must close
   * @throws IllegalArgumentException if a column is unknown or either nonzero endpoint lacks stable
   *     row IDs
   * @throws IOException if the stream cannot be opened
   */
  public ArrowReader getInsertedRows(DeltaScanOptions options) throws IOException {
    return openRowStream(options, this::nativeGetInsertedRows);
  }

  private native void nativeGetInsertedRows(long streamAddress, DeltaScanOptions options)
      throws IOException;

  /** Stream updated rows with all user columns. See {@link #getUpdatedRows(DeltaScanOptions)}. */
  public ArrowReader getUpdatedRows() throws IOException {
    return getUpdatedRows(DeltaScanOptions.builder().build());
  }

  /**
   * Stream rows present at both versions that changed within the range.
   *
   * <p>Values come from the end snapshot. The reader always appends {@code _rowid}, {@code
   * _row_created_at_version}, and {@code _row_last_updated_at_version} to the selected user
   * columns.
   *
   * <pre>{@code
   * DeltaScanOptions options = DeltaScanOptions.builder().columns(List.of("id")).build();
   * try (ArrowReader reader = delta.getUpdatedRows(options)) {
   *   // Read the selected columns.
   * }
   * }</pre>
   *
   * @param options scan options for this read only
   * @return a reader that the caller must close
   * @throws NullPointerException if options is null
   * @throws IllegalArgumentException if the delta is closed, a column is unknown in the end
   *     snapshot, or either nonzero endpoint lacks stable row IDs
   * @throws IOException if the stream cannot be opened
   */
  public ArrowReader getUpdatedRows(DeltaScanOptions options) throws IOException {
    return openRowStream(options, this::nativeGetUpdatedRows);
  }

  private native void nativeGetUpdatedRows(long streamAddress, DeltaScanOptions options)
      throws IOException;

  /** Stream upserted rows with all user columns. See {@link #getUpsertedRows(DeltaScanOptions)}. */
  public ArrowReader getUpsertedRows() throws IOException {
    return getUpsertedRows(DeltaScanOptions.builder().build());
  }

  /**
   * Stream rows inserted or updated in the range and still present at the end version. A row
   * inserted and then updated in the range appears once.
   *
   * <p>Values come from the end snapshot. The reader always appends {@code _rowid}, {@code
   * _row_created_at_version}, and {@code _row_last_updated_at_version} to the selected user
   * columns.
   *
   * <pre>{@code
   * DeltaScanOptions options = DeltaScanOptions.builder().columns(List.of("id")).build();
   * try (ArrowReader reader = delta.getUpsertedRows(options)) {
   *   // Read the selected columns.
   * }
   * }</pre>
   *
   * @param options scan options for this read only
   * @return a reader that the caller must close
   * @throws NullPointerException if options is null
   * @throws IllegalArgumentException if the delta is closed, the range is reversed, a column is
   *     unknown or duplicated in the end snapshot, or either nonzero endpoint lacks stable row IDs
   * @throws IOException if the stream cannot be opened
   */
  public ArrowReader getUpsertedRows(DeltaScanOptions options) throws IOException {
    return openRowStream(options, this::nativeGetUpsertedRows);
  }

  private native void nativeGetUpsertedRows(long streamAddress, DeltaScanOptions options)
      throws IOException;

  @FunctionalInterface
  private interface RowStreamOpener {
    void open(long streamAddress, DeltaScanOptions options) throws IOException;
  }

  private ArrowReader openRowStream(DeltaScanOptions options, RowStreamOpener opener)
      throws IOException {
    Preconditions.checkNotNull(options);
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDeltaHandle != 0, "DatasetDelta is closed");
      BufferAllocator allocator = dataset.allocator();
      try (ArrowArrayStream s = ArrowArrayStream.allocateNew(allocator)) {
        opener.open(s.memoryAddress(), options);
        return Data.importArrayStream(allocator, s);
      }
    }
  }

  /**
   * Return a streaming ArrowReader of the row ids deleted in the range.
   *
   * <p>The batches carry a single {@code _rowid} column. Requires stable row ids.
   */
  public ArrowReader getDeletedRowIds() throws IOException {
    try (LockManager.ReadLock readLock = lockManager.acquireReadLock()) {
      Preconditions.checkArgument(nativeDeltaHandle != 0, "DatasetDelta is closed");
      BufferAllocator allocator = dataset.allocator();
      try (ArrowArrayStream s = ArrowArrayStream.allocateNew(allocator)) {
        nativeGetDeletedRowIds(s.memoryAddress());
        return Data.importArrayStream(allocator, s);
      }
    }
  }

  private native void nativeGetDeletedRowIds(long streamAddress) throws IOException;

  @Override
  public void close() {
    try (LockManager.WriteLock writeLock = lockManager.acquireWriteLock()) {
      if (nativeDeltaHandle != 0) {
        releaseNativeDelta(nativeDeltaHandle);
        nativeDeltaHandle = 0;
      }
    }
  }

  private native void releaseNativeDelta(long handle);
}
