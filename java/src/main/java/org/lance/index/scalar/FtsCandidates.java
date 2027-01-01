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
package org.lance.index.scalar;

/** Ranked candidates from a row-level inverted index on one dataset snapshot. */
public final class FtsCandidates {
  private final long[] rowIds;
  private final float[] scores;

  private FtsCandidates(long[] rowIds, float[] scores) {
    this.rowIds = rowIds;
    this.scores = scores;
  }

  /** Logical row IDs in descending score order. IDs belong to the searched dataset only. */
  public long[] getRowIds() {
    return rowIds;
  }

  /** BM25 scores aligned with {@link #getRowIds()}. */
  public float[] getScores() {
    return scores;
  }
}
