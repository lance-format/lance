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

import org.lance.Dataset;

/**
 * An exact vector distance and logical row ID returned by {@link Dataset#refineVectorCandidates}.
 */
public final class RefinedVectorCandidate {
  private final long rowId;
  private final float distance;

  private RefinedVectorCandidate(long rowId, float distance) {
    this.rowId = rowId;
    this.distance = distance;
  }

  /** Returns the logical row ID with its original unsigned 64-bit representation. */
  public long getRowId() {
    return rowId;
  }

  /** Returns the exact distance to this candidate, where lower values rank first. */
  public float getDistance() {
    return distance;
  }
}
