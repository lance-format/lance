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

/**
 * A count of distinct visible rows matching a scan, before pagination. Check the relation before
 * treating the count as exact.
 *
 * <pre>{@code
 * TotalHits hits = result.getTotalHits();
 * boolean exact = hits.getRelation() == HitRelation.EXACT;
 * }</pre>
 */
public final class TotalHits {
  private final long value;
  private final HitRelation relation;

  // Called from JNI using HitRelation::as_str().
  private TotalHits(long value, String relation) {
    this.value = value;
    this.relation = HitRelation.fromRustString(relation);
  }

  /** Returns the exact count or the requested threshold. */
  public long getValue() {
    return value;
  }

  /** Returns how the value relates to the full count. */
  public HitRelation getRelation() {
    return relation;
  }
}
