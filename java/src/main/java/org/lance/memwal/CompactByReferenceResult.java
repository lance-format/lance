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

import com.google.common.base.MoreObjects;

/** Result of {@link org.lance.Dataset#compactSsTablesByReference}. */
public class CompactByReferenceResult {
  private final boolean committed;
  private final long version;
  private final long indexVersion;
  private final long compactedGeneration;
  private final long adoptedFragments;
  private final long adoptedRows;
  private final long deletedBaseRows;
  private final long deletedSstableRows;
  private final long adoptedIndexSegments;
  private final long removedBases;
  private final int attempts;
  private final long remainingSstables;

  public CompactByReferenceResult(
      boolean committed,
      long version,
      long indexVersion,
      long compactedGeneration,
      long adoptedFragments,
      long adoptedRows,
      long deletedBaseRows,
      long deletedSstableRows,
      long adoptedIndexSegments,
      long removedBases,
      int attempts,
      long remainingSstables) {
    this.committed = committed;
    this.version = version;
    this.indexVersion = indexVersion;
    this.compactedGeneration = compactedGeneration;
    this.adoptedFragments = adoptedFragments;
    this.adoptedRows = adoptedRows;
    this.deletedBaseRows = deletedBaseRows;
    this.deletedSstableRows = deletedSstableRows;
    this.adoptedIndexSegments = adoptedIndexSegments;
    this.removedBases = removedBases;
    this.attempts = attempts;
    this.remainingSstables = remainingSstables;
  }

  /**
   * Whether the pass committed. {@code false} means another compactor already compacted every
   * requested generation.
   */
  public boolean committed() {
    return committed;
  }

  /** Table version the pass committed, or 0 when skipped. */
  public long version() {
    return version;
  }

  /**
   * Table version of the separate commit that adopted the SSTables' index segments, made after
   * {@link #version()}; 0 when no segment was adopted.
   */
  public long indexVersion() {
    return indexVersion;
  }

  /** Generation the shard's compaction watermark covers. */
  public long compactedGeneration() {
    return compactedGeneration;
  }

  /** SSTables adopted as table fragments. */
  public long adoptedFragments() {
    return adoptedFragments;
  }

  /** Live rows the adopted fragments contribute. */
  public long adoptedRows() {
    return adoptedRows;
  }

  /** Table rows deleted because an incoming primary key replaced or deleted them. */
  public long deletedBaseRows() {
    return deletedBaseRows;
  }

  /** SSTable rows hidden because a newer generation superseded them or they are tombstones. */
  public long deletedSstableRows() {
    return deletedSstableRows;
  }

  /** SSTable index segments added to the table's indexes. */
  public long adoptedIndexSegments() {
    return adoptedIndexSegments;
  }

  /**
   * Base paths of earlier adopted generations that the pass's commit removed because it dropped
   * their last reference.
   */
  public long removedBases() {
    return removedBases;
  }

  /** Commit attempts, counting the one that succeeded. */
  public int attempts() {
    return attempts;
  }

  /** Requested SSTables left for later passes, each compacting the next batch. */
  public long remainingSstables() {
    return remainingSstables;
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("committed", committed)
        .add("version", version)
        .add("indexVersion", indexVersion)
        .add("compactedGeneration", compactedGeneration)
        .add("adoptedFragments", adoptedFragments)
        .add("adoptedRows", adoptedRows)
        .add("deletedBaseRows", deletedBaseRows)
        .add("deletedSstableRows", deletedSstableRows)
        .add("adoptedIndexSegments", adoptedIndexSegments)
        .add("removedBases", removedBases)
        .add("attempts", attempts)
        .add("remainingSstables", remainingSstables)
        .toString();
  }
}
