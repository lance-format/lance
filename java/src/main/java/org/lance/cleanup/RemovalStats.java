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
package org.lance.cleanup;

/** Statistics returned by dataset cleanup. */
public class RemovalStats {
  private final long bytesRemoved;
  private final boolean bytesRemovedIsEstimate;
  private final long oldVersions;
  private final long dataFilesRemoved;
  private final long transactionFilesRemoved;
  private final long indexFilesRemoved;
  private final long deletionFilesRemoved;
  private final long columnManifestsRemoved;
  private final long failedDeletes;

  public RemovalStats(long bytesRemoved, long oldVersions) {
    this(bytesRemoved, oldVersions, 0L, 0L, 0L, 0L, 0L);
  }

  public RemovalStats(
      long bytesRemoved,
      long oldVersions,
      long dataFilesRemoved,
      long transactionFilesRemoved,
      long indexFilesRemoved,
      long deletionFilesRemoved) {
    this(
        bytesRemoved,
        oldVersions,
        dataFilesRemoved,
        transactionFilesRemoved,
        indexFilesRemoved,
        deletionFilesRemoved,
        0L);
  }

  public RemovalStats(
      long bytesRemoved,
      long oldVersions,
      long dataFilesRemoved,
      long transactionFilesRemoved,
      long indexFilesRemoved,
      long deletionFilesRemoved,
      long failedDeletes) {
    this(
        bytesRemoved,
        false,
        oldVersions,
        dataFilesRemoved,
        transactionFilesRemoved,
        indexFilesRemoved,
        deletionFilesRemoved,
        0L,
        failedDeletes);
  }

  /**
   * @param bytesRemovedIsEstimate true when {@code bytesRemoved} may be a lower bound, because the
   *     fast path derives some sizes without an object listing.
   */
  public RemovalStats(
      long bytesRemoved,
      boolean bytesRemovedIsEstimate,
      long oldVersions,
      long dataFilesRemoved,
      long transactionFilesRemoved,
      long indexFilesRemoved,
      long deletionFilesRemoved,
      long failedDeletes) {
    this(
        bytesRemoved,
        bytesRemovedIsEstimate,
        oldVersions,
        dataFilesRemoved,
        transactionFilesRemoved,
        indexFilesRemoved,
        deletionFilesRemoved,
        0L,
        failedDeletes);
  }

  /**
   * @param bytesRemovedIsEstimate true when {@code bytesRemoved} may be a lower bound, because the
   *     fast path derives some sizes without an object listing.
   * @param columnManifestsRemoved immutable column-group manifest objects removed
   */
  public RemovalStats(
      long bytesRemoved,
      boolean bytesRemovedIsEstimate,
      long oldVersions,
      long dataFilesRemoved,
      long transactionFilesRemoved,
      long indexFilesRemoved,
      long deletionFilesRemoved,
      long columnManifestsRemoved,
      long failedDeletes) {
    this.bytesRemoved = bytesRemoved;
    this.bytesRemovedIsEstimate = bytesRemovedIsEstimate;
    this.oldVersions = oldVersions;
    this.dataFilesRemoved = dataFilesRemoved;
    this.transactionFilesRemoved = transactionFilesRemoved;
    this.indexFilesRemoved = indexFilesRemoved;
    this.deletionFilesRemoved = deletionFilesRemoved;
    this.columnManifestsRemoved = columnManifestsRemoved;
    this.failedDeletes = failedDeletes;
  }

  public long getBytesRemoved() {
    return bytesRemoved;
  }

  /** True when {@link #getBytesRemoved()} may be a lower bound. */
  public boolean isBytesRemovedEstimate() {
    return bytesRemovedIsEstimate;
  }

  public long getOldVersions() {
    return oldVersions;
  }

  public long getDataFilesRemoved() {
    return dataFilesRemoved;
  }

  public long getTransactionFilesRemoved() {
    return transactionFilesRemoved;
  }

  public long getIndexFilesRemoved() {
    return indexFilesRemoved;
  }

  public long getDeletionFilesRemoved() {
    return deletionFilesRemoved;
  }

  /** Number of immutable column-group manifest objects removed. */
  public long getColumnManifestsRemoved() {
    return columnManifestsRemoved;
  }

  /**
   * Number of objects cleanup tried and failed to delete.
   *
   * <p>Cleanup is best effort: a failed delete is counted here and the sweep continues, so a
   * non-zero value means the cleanup completed but did not remove everything it identified. The
   * files it could not remove are still unreferenced and a later cleanup will retry them. Callers
   * that treat cleanup as all-or-nothing should check this rather than rely on the call throwing.
   */
  public long getFailedDeletes() {
    return failedDeletes;
  }
}
