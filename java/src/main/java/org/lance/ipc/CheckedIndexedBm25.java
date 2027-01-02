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

import org.lance.Dataset;
import org.lance.LockManager;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.vector.ipc.ArrowReader;

import java.util.Arrays;
import java.util.List;
import java.util.Optional;
import java.util.UUID;
import java.util.stream.Collectors;

/**
 * A reusable, process-local BM25 scorer bound to one checked dataset snapshot. Create it with
 * {@link Dataset#prepareIndexedBm25}. Keep the dataset and its allocator open for the lifetime of
 * the context and its readers.
 *
 * <pre>{@code
 * try (CheckedIndexedBm25 context = dataset.prepareIndexedBm25(query, options);
 *      ArrowReader reader = context.searchIndexedSegments(assignedIds, 10)) {
 *   while (reader.loadNextBatch()) {
 *     // Read this segment's candidates.
 *   }
 * }
 * }</pre>
 */
public final class CheckedIndexedBm25 implements AutoCloseable {
  private final Dataset dataset;
  private final String snapshotIdentity;
  private final List<UUID> segmentOrder;
  private final LockManager lockManager = new LockManager();
  private long nativeHandle;

  private CheckedIndexedBm25(Dataset dataset, String identity, String[] segments) {
    this.dataset = dataset;
    snapshotIdentity = identity;
    segmentOrder =
        Arrays.stream(segments).map(UUID::fromString).collect(Collectors.toUnmodifiableList());
  }

  /** Returns the verified snapshot identity. */
  public String getSnapshotIdentity() {
    return snapshotIdentity;
  }

  /** Returns immutable committed segment IDs in native index order, not UUID sort order. */
  public List<UUID> getSegmentOrder() {
    return segmentOrder;
  }

  /** Searches all matches on each assigned segment, without a candidate limit. */
  public ArrowReader searchIndexedSegments(List<UUID> segmentUuids) {
    return search(segmentUuids, Optional.empty());
  }

  /**
   * Searches unique segments from {@link #getSegmentOrder()} using the same global statistics. The
   * limit applies to each segment independently. Zero still validates the complete assignment.
   * Empty assignments return no candidates. Unindexed rows are never searched.
   *
   * <p>The caller owns the reader. Results are grouped by native ordinal then local rank with
   * non-null columns row_id (uint64), score (float32), segment_uuid (utf8), segment_ordinal
   * (uint64), and segment_rank (uint64). For global merging, sort by descending score and use the
   * schema metadata key {@code lance.fts.rank_policy} to break ties: {@code segment_ordinal_rank}
   * uses ordinal then rank; {@code score_rowaddr} uses the physical address resolved from the
   * pinned snapshot, not the stable row ID. Callers are responsible for coverage and final ranking.
   */
  public ArrowReader searchIndexedSegments(List<UUID> segmentUuids, int segmentLimit) {
    if (segmentLimit < 0) {
      throw new IllegalArgumentException("segmentLimit must be nonnegative");
    }
    return search(segmentUuids, Optional.of(segmentLimit));
  }

  private ArrowReader search(List<UUID> segments, Optional<Integer> limit) {
    String[] ids = segments.stream().map(UUID::toString).toArray(String[]::new);
    try (LockManager.ReadLock read = lockManager.acquireReadLock();
        LockManager.ReadLock datasetRead = dataset.acquireReadLock();
        ArrowArrayStream stream = ArrowArrayStream.allocateNew(dataset.allocator())) {
      if (nativeHandle == 0) {
        throw new IllegalStateException("BM25 context is closed");
      }
      nativeSearch(ids, limit, stream.memoryAddress());
      return LanceScanner.importStream(dataset.allocator(), stream);
    }
  }

  private native void nativeSearch(String[] ids, Optional<Integer> limit, long streamAddress);

  /** Releases this context. Readers already returned retain their prepared state. */
  @Override
  public void close() {
    try (LockManager.WriteLock write = lockManager.acquireWriteLock()) {
      if (nativeHandle != 0) {
        nativeClose();
      }
    }
  }

  private native void nativeClose();
}
