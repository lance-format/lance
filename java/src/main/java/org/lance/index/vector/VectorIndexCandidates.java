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

import org.lance.index.DistanceType;

/**
 * Approximate candidates in native index distance units, grouped in input query order.
 *
 * <p>Within each query, results are ordered by ascending distance and then unsigned row ID. Compare
 * distances from separate searches only when their metrics and scales match.
 */
public final class VectorIndexCandidates {
  private final DistanceType metric;
  private final float distanceScale;
  private final long[][] rowIds;
  private final float[][] distances;

  private VectorIndexCandidates(
      DistanceType metric, float distanceScale, long[][] rowIds, float[][] distances) {
    this.metric = metric;
    this.distanceScale = distanceScale;
    this.rowIds = rowIds;
    this.distances = distances;
  }

  public DistanceType getMetric() {
    return metric;
  }

  /** The multiplier that converts exact metric distances to native index units. */
  public float getDistanceScale() {
    return distanceScale;
  }

  /** One array of logical row IDs per query, including empty results. */
  public long[][] getRowIds() {
    return rowIds;
  }

  /** One array of approximate distances per query, aligned with {@link #getRowIds()}. */
  public float[][] getDistances() {
    return distances;
  }
}
