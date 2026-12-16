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

import java.util.Objects;
import java.util.UUID;

/**
 * Preselected IVF partitions and query-to-centroid distances for one snapshot and index segment.
 *
 * <p>Arrays are retained by reference. Keep them unchanged while a search uses these assignments.
 */
public final class IvfPartitionAssignments {
  private final long version;
  private final UUID segmentId;
  private final int[][] partitionIds;
  private final float[][] centroidDistances;

  /**
   * @param version the numbered dataset snapshot used to compute the assignments
   * @param segmentId the UUID of the index segment on that snapshot
   * @param partitionIds one ordered list of zero-based partition IDs for each input query
   * @param centroidDistances the corresponding query-to-centroid distances in native index units
   */
  public IvfPartitionAssignments(
      long version, UUID segmentId, int[][] partitionIds, float[][] centroidDistances) {
    this.version = version;
    this.segmentId = Objects.requireNonNull(segmentId, "segmentId cannot be null");
    this.partitionIds = Objects.requireNonNull(partitionIds, "partitionIds cannot be null");
    this.centroidDistances =
        Objects.requireNonNull(centroidDistances, "centroidDistances cannot be null");
  }

  public long getVersion() {
    return version;
  }

  public UUID getSegmentId() {
    return segmentId;
  }

  public int[][] getPartitionIds() {
    return partitionIds;
  }

  public float[][] getCentroidDistances() {
    return centroidDistances;
  }
}
